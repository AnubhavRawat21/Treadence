"""
inference_api.py – FastAPI Inference Server for the Self-Pruning Network
=========================================================================
Author  : Anubhav Rawat
Task    : Tredence AI Engineering Internship – Future Scope Demo

Description
-----------
A fully functional REST API that serves the trained Self-Pruning Network
for real-time CIFAR-10 image classification.  Demonstrates how a pruned
model (~40–70% sparser weights) can be wrapped in an async FastAPI endpoint
for high-performance, production-grade inference.

Key design choices:
    * Model loaded once at startup (not per-request) – avoids repeated I/O.
    * Async endpoint (`async def predict`) – FastAPI's event loop handles
      concurrent requests without blocking, ideal for burst inference loads.
    * Top-k predictions returned – more informative than argmax alone.
    * /health and /metrics endpoints for observability (SRE best practice).
    * Graceful degradation – returns 400 with descriptive error if the image
      cannot be decoded.

Usage
-----
    pip install fastapi uvicorn Pillow
    uvicorn inference_api:app --reload --host 0.0.0.0 --port 8000

    # Then test with curl:
    curl -X POST http://localhost:8000/predict \\
         -F "file=@my_image.png"

    # Or visit the interactive Swagger UI:
    http://localhost:8000/docs
"""

import io
import logging
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torchvision.transforms as T
from PIL import Image

# FastAPI imports – installs: pip install fastapi uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

# Import model components from the training script
from self_pruning_nn import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    DEVICE,
    LAMBDA_VALUES,
    SelfPruningNet,
    compute_sparsity,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CIFAR-10 class labels
# ---------------------------------------------------------------------------
CLASSES: List[str] = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# ---------------------------------------------------------------------------
# Image preprocessing pipeline (matches CIFAR-10 test transform)
# ---------------------------------------------------------------------------
PREPROCESS = T.Compose([
    T.Resize((32, 32)),
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------
_MODEL: SelfPruningNet | None = None
_MODEL_LAMBDA: float | None = None
_MODEL_SPARSITY: float | None = None
_REQUEST_COUNT: int = 0
_ERROR_COUNT: int = 0
_START_TIME: float = time.time()


# ===========================================================================
# FastAPI app
# ===========================================================================

app = FastAPI(
    title="Self-Pruning Network — CIFAR-10 Inference API",
    description=(
        "High-performance inference API for the Tredence AI Engineering case study. "
        "Serves a self-pruning feed-forward network trained on CIFAR-10 "
        "with L1 gate regularisation.\n\n"
        "**Endpoints**:\n"
        "- `POST /predict` — classify an image file\n"
        "- `GET  /health`  — liveness check\n"
        "- `GET  /metrics` — model and server stats\n"
        "- `GET  /model-info` — architecture summary"
    ),
    version="1.0.0",
    contact={
        "name"  : "Anubhav Rawat",
        "email" : "anubhav@example.com",
    },
)


# ===========================================================================
# Startup: load the best available checkpoint
# ===========================================================================

@app.on_event("startup")
async def load_model() -> None:
    """Load the best trained checkpoint at server startup.

    Priority order (best accuracy generally at lowest λ):
        checkpoint_lambda_0.0001.pt → 0.0010.pt → 0.0100.pt

    If no checkpoint is found, the server starts with a randomly-initialised
    model and logs a warning.
    """
    global _MODEL, _MODEL_LAMBDA, _MODEL_SPARSITY

    _MODEL = SelfPruningNet().to(DEVICE)
    _MODEL.eval()

    # Try checkpoints in ascending λ order (best accuracy first)
    for lam in LAMBDA_VALUES:
        ckpt_path = Path(f"checkpoint_lambda_{lam:.4f}.pt")
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
            state = {k: v.to(DEVICE) for k, v in ckpt["model_state"].items()}
            _MODEL.load_state_dict(state)
            _MODEL_LAMBDA   = ckpt.get("lambda", lam)
            _MODEL_SPARSITY = compute_sparsity(_MODEL)
            logger.info(
                "Loaded checkpoint: %s | λ=%.5f | sparsity=%.2f%%",
                ckpt_path, _MODEL_LAMBDA, _MODEL_SPARSITY * 100,
            )
            return

    logger.warning(
        "No checkpoints found. Run self_pruning_nn.py first to train the model. "
        "Serving with randomly-initialised weights."
    )
    _MODEL_SPARSITY = compute_sparsity(_MODEL)


# ===========================================================================
# Helper
# ===========================================================================

def _decode_image(raw_bytes: bytes) -> Image.Image:
    """Decode raw bytes to a PIL Image and convert to RGB.

    Args:
        raw_bytes : Raw image file bytes.

    Returns:
        PIL Image in RGB mode.

    Raises:
        HTTPException(400): If the bytes cannot be decoded as an image.
    """
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return image
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode image: {exc}",
        ) from exc


# ===========================================================================
# Endpoints
# ===========================================================================

@app.post(
    "/predict",
    summary="Classify a CIFAR-10 image",
    response_description="Top-k class predictions with confidence scores",
)
async def predict(
    file: UploadFile = File(..., description="Image file (PNG, JPEG, etc.)"),
    top_k: int = 3,
) -> Dict:
    """Accept an uploaded image and return the top-k CIFAR-10 class predictions.

    The image is resized to 32×32 (CIFAR-10 resolution), normalised, and
    passed through the pruned Self-Pruning Network.

    Args:
        file  : Uploaded image file.
        top_k : Number of top predictions to return (default 3).

    Returns:
        JSON dict with ``filename``, ``predictions`` (list of class/confidence),
        ``inference_time_ms``, and ``model_sparsity_pct``.

    Raises:
        HTTPException(400): If the upload cannot be decoded as an image.
        HTTPException(503): If the model is not yet loaded.
    """
    global _REQUEST_COUNT, _ERROR_COUNT

    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded.")

    _REQUEST_COUNT += 1

    try:
        raw = await file.read()
        image = _decode_image(raw)

        # Preprocess
        tensor: torch.Tensor = PREPROCESS(image).unsqueeze(0).to(DEVICE)  # (1, 3, 32, 32)

        # Inference
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = _MODEL(tensor)                          # (1, 10)
            probs  = torch.softmax(logits, dim=1)[0]         # (10,)
        inference_ms = (time.perf_counter() - t0) * 1000

        # Top-k
        top_k = min(top_k, len(CLASSES))
        topk_probs, topk_idx = probs.topk(top_k)
        predictions = [
            {"rank": i + 1, "class": CLASSES[idx.item()], "confidence": round(p.item(), 6)}
            for i, (idx, p) in enumerate(zip(topk_idx, topk_probs))
        ]

        logger.info(
            "Predict | file=%s | top1=%s (%.3f) | latency=%.2fms",
            file.filename,
            predictions[0]["class"],
            predictions[0]["confidence"],
            inference_ms,
        )

        return {
            "filename"          : file.filename,
            "predictions"       : predictions,
            "inference_time_ms" : round(inference_ms, 3),
            "model_sparsity_pct": round((_MODEL_SPARSITY or 0.0) * 100, 2),
            "model_lambda"      : _MODEL_LAMBDA,
        }

    except HTTPException:
        _ERROR_COUNT += 1
        raise
    except Exception as exc:
        _ERROR_COUNT += 1
        logger.error("Prediction error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.get(
    "/health",
    summary="Liveness check",
    response_description="Server health status",
)
async def health() -> Dict:
    """Return 200 if the server is running and the model is loaded.

    Raises:
        HTTPException(503): If the model has not been loaded yet.
    """
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not yet initialised.")
    return {"status": "ok", "device": str(DEVICE)}


@app.get(
    "/metrics",
    summary="Server and model metrics",
    response_description="Operational statistics",
)
async def metrics() -> Dict:
    """Return operational metrics useful for monitoring dashboards.

    Returns:
        JSON dict with uptime, request counts, and model sparsity.
    """
    uptime_s = time.time() - _START_TIME
    return {
        "uptime_seconds"    : round(uptime_s, 1),
        "total_requests"    : _REQUEST_COUNT,
        "total_errors"      : _ERROR_COUNT,
        "error_rate_pct"    : round(_ERROR_COUNT / max(_REQUEST_COUNT, 1) * 100, 2),
        "model_sparsity_pct": round((_MODEL_SPARSITY or 0.0) * 100, 2),
        "model_lambda"      : _MODEL_LAMBDA,
        "device"            : str(DEVICE),
    }


@app.get(
    "/model-info",
    summary="Model architecture information",
    response_description="Parameter counts and sparsity details",
)
async def model_info() -> Dict:
    """Return parameter counts and sparsity breakdown for the loaded model.

    Returns:
        JSON dict with total, gate, and weight parameter counts plus sparsity.
    """
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded.")

    param_info = _MODEL.count_parameters()
    return {
        "architecture"      : "SelfPruningNet (5× PrunableLinear + BN + Dropout)",
        "total_parameters"  : param_info["total"],
        "gate_parameters"   : param_info["gate"],
        "weight_parameters" : param_info["weight"],
        "sparsity_pct"      : round((_MODEL_SPARSITY or 0.0) * 100, 2),
        "lambda_trained"    : _MODEL_LAMBDA,
        "cifar10_classes"   : CLASSES,
    }


# ===========================================================================
# Dev runner
# ===========================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("inference_api:app", host="0.0.0.0", port=8000, reload=True)
