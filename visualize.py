"""
visualize.py – Standalone Visualisation Script
===============================================
Author  : Anubhav Rawat
Task    : Tredence AI Engineering Internship – Technical Case Study

Description
-----------
Load saved model checkpoints produced by self_pruning_nn.py and regenerate
all figures without re-training.  Useful for iterating on plot aesthetics or
sharing results after training completes on a remote machine.

Usage
-----
    python visualize.py

Requires checkpoint files produced by self_pruning_nn.py:
    checkpoint_lambda_0.0001.pt
    checkpoint_lambda_0.0010.pt
    checkpoint_lambda_0.0100.pt
"""

import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from self_pruning_nn import (
    DEVICE,
    LAMBDA_VALUES,
    SPARSITY_THRESHOLD,
    SelfPruningNet,
    compute_sparsity,
    evaluate,
    get_cifar10_loaders,
    plot_accuracy_vs_sparsity,
    plot_gate_histogram,
    plot_training_curves,
    print_results_table,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_checkpoint(lambda_reg: float) -> tuple:
    """Load a saved checkpoint for the given λ value.

    Args:
        lambda_reg : The λ value whose checkpoint to load.

    Returns:
        Tuple ``(model, history)`` where ``model`` is a loaded SelfPruningNet
        and ``history`` is the epoch-level training history dict (or ``None``
        if not present in an older checkpoint).

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
    """
    path = Path(f"checkpoint_lambda_{lambda_reg:.4f}.pt")
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint '{path}' not found. Run self_pruning_nn.py first."
        )

    ckpt = torch.load(str(path), map_location=DEVICE, weights_only=False)
    model = SelfPruningNet().to(DEVICE)
    model.load_state_dict({k: v.to(DEVICE) for k, v in ckpt["model_state"].items()})
    model.eval()

    history = ckpt.get("history", None)  # present in checkpoints from updated script

    logger.info("Loaded checkpoint: %s", path)
    return model, history


def main() -> None:
    """Load all checkpoints, evaluate, and regenerate every figure.

    Steps:
        1. Load CIFAR-10 test loader (for re-evaluation).
        2. For each λ, load the checkpoint and evaluate accuracy/sparsity.
        3. Print the summary results table.
        4. Generate gate histograms for all models.
        5. Generate training curves (if history saved in checkpoint).
        6. Generate accuracy vs. sparsity scatter plot.
    """
    _, test_loader = get_cifar10_loaders()

    results = []
    for lam in LAMBDA_VALUES:
        try:
            model, history = load_checkpoint(lam)
            metrics  = evaluate(model, test_loader)
            sparsity = compute_sparsity(model)

            results.append({
                "lambda"       : lam,
                "test_accuracy": metrics["accuracy"],
                "sparsity"     : sparsity,
                "train_time_s" : 0.0,   # not available post-hoc
                "model"        : model,
                "history"      : history,
            })

            logger.info(
                "λ=%.5f | Acc=%.4f | Sparsity=%.4f",
                lam, metrics["accuracy"], sparsity,
            )

        except FileNotFoundError as exc:
            logger.warning("%s — skipping.", exc)

    if not results:
        logger.error("No checkpoints found. Run self_pruning_nn.py first.")
        return

    # ---- Summary table -----------------------------------------------
    print_results_table(results)

    # ---- Gate histograms (best + all) --------------------------------
    best = max(results, key=lambda r: r["test_accuracy"])
    plot_gate_histogram(best["model"], best["lambda"], "gate_histogram_best.png")

    for r in results:
        plot_gate_histogram(
            r["model"], r["lambda"],
            f"gate_histogram_lambda_{r['lambda']:.4f}.png",
        )

    # ---- Training curves (only if history was stored) ----------------
    for r in results:
        if r["history"] is not None:
            plot_training_curves(
                r["history"], r["lambda"],
                save_path=f"training_curves_lambda_{r['lambda']:.4f}.png",
            )
        else:
            logger.warning(
                "λ=%.5f: no training history in checkpoint — "
                "re-run self_pruning_nn.py to enable curve plots.",
                r["lambda"],
            )

    # ---- Accuracy vs Sparsity ----------------------------------------
    if len(results) > 1:
        plot_accuracy_vs_sparsity(results, "acc_vs_sparsity.png")

    logger.info("Visualisation complete. Check generated .png files.")


if __name__ == "__main__":
    main()
