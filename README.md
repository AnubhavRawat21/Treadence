# 🧠 The Self-Pruning Neural Network
### Tredence AI Engineering Internship – Technical Case Study

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Code Style: PEP8](https://img.shields.io/badge/code%20style-PEP8-brightgreen)](https://peps.python.org/pep-0008/)

---

## 📌 Overview

This repository implements a **self-pruning feed-forward neural network** trained on **CIFAR-10** using PyTorch. The core innovation is a custom `PrunableLinear` layer that learns *when to ignore its own weights* through learnable **gate scores** regularised with an **L1 penalty on sigmoid activations**.

The result: a single training run that *simultaneously* learns to:
1. **Classify images** (cross-entropy objective)
2. **Prune redundant weight connections** (L1 gate regularisation)

No manual pruning thresholds, no two-phase train-then-prune pipeline — **the sparsity emerges automatically**.

---

## 📂 Repository Structure

```
.
├── self_pruning_nn.py   # Core: PrunableLinear, SelfPruningNet, training loop, sweep
├── inference_api.py     # FastAPI inference server (production-ready)
├── visualize.py         # Load saved checkpoints → regenerate all plots
├── requirements.txt     # Python dependencies
└── README.md            # This report
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/self-pruning-nn.git
cd self-pruning-nn

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full λ-sweep experiment (auto-downloads CIFAR-10)
python self_pruning_nn.py

# 4. Quick 1-epoch smoke test (no GPU needed, ~2 min)
python self_pruning_nn.py --dry-run

# 5. Regenerate all plots from saved checkpoints (no re-training)
python visualize.py

# 6. Start the FastAPI inference server
uvicorn inference_api:app --reload --port 8000
```

> **GPU Acceleration**: Device placement is **fully automatic** — CUDA if available, CPU otherwise. No manual configuration required.

---

## ⚙️ Architecture

### `PrunableLinear` — The Core Building Block

Unlike `nn.Linear`, `PrunableLinear` maintains **two** learnable parameter tensors of identical shape `(out_features, in_features)`:

| Parameter     | Shape           | Init         | Role |
|---------------|-----------------|--------------|------|
| `weight`      | `(out, in)`     | Kaiming uniform | Standard learnable weights |
| `gate_scores` | `(out, in)`     | **Zero** → sigmoid(0)=0.5 | Learnable gate logits |

**Forward pass (3 lines of math):**
```python
mask   = sigmoid(gate_scores)      # continuous gate ∈ (0, 1)
W_eff  = mask * weight             # element-wise: gate kills weight
output = F.linear(x, W_eff, bias)  # manual — NO nn.Linear used internally
```

> **Why `F.linear` instead of `nn.Linear`?**  
> `F.linear` gives direct control over the effective weight matrix `W_eff = mask * weight`. Wrapping `nn.Linear` would require weight hooks and doesn't cleanly support this pattern.

### Network Architecture

```
Input (3 × 32 × 32)
       │
    Flatten                              → 3,072-dim vector
       │
PrunableLinear(3072 → 1024)  ← 3,146,752 gate params
   + BatchNorm1d(1024)  + ReLU  + Dropout(0.3)
       │
PrunableLinear(1024 → 512)   ←   524,288 gate params
   + BatchNorm1d( 512)  + ReLU  + Dropout(0.3)
       │
PrunableLinear( 512 → 256)   ←   131,072 gate params
   + BatchNorm1d( 256)  + ReLU  + Dropout(0.3)
       │
PrunableLinear( 256 → 128)   ←    32,768 gate params
   + BatchNorm1d( 128)  + ReLU
       │
PrunableLinear( 128 →  10)   ←     1,280 gate params
       │
   Logits (10 classes)                  Total gate params: ~3.84 M
```

**Why a deep FFN, not a CNN?**  
A CNN with shared convolutional filters has far fewer gate parameters (~thousands). Using a deep FFN on flattened CIFAR-10 inputs maximises the number of gates (~3.84 M), making the sparsity patterns **dramatic and clearly visualisable**.

---

## 📐 Loss Function

$$\mathcal{L}_{\text{total}} = \underbrace{\mathcal{L}_{\text{CE}}(\hat{y},\, y)}_{\text{task loss}} \;+\; \lambda \cdot \underbrace{\sum_{\ell=1}^{L} \left\|\sigma\!\left(\mathbf{G}^{(\ell)}\right)\right\|_1}_{\text{gate sparsity penalty}}$$

| Term | Symbol | Description |
|------|--------|-------------|
| Cross-entropy loss | $\mathcal{L}_{\text{CE}}$ | Standard multi-class classification loss |
| Gate L1 penalty | $\lambda \cdot \|\sigma(G)\|_1$ | Pushes gate values toward zero |
| Regularisation weight | $\lambda$ | Controls sparsity–accuracy trade-off |

---

## 🔬 Why L1 on Sigmoid Gates Induces Sparsity

This is the **central theoretical insight** of the design. Understanding why L1 works (and L2 does not) is the key to understanding the whole system.

### The Gradient Argument

To see why L1 forces true sparsity, consider the gradient of the penalty term with respect to a single gate score $g$:

$$\frac{\partial}{\partial g}\!\left[\lambda \cdot \sigma(g)\right]
= \lambda \cdot \underbrace{\sigma(g)\!\left(1 - \sigma(g)\right)}_{\text{sigmoid derivative}} \cdot \underbrace{\text{sign}\!\left(\sigma(g)\right)}_{\to +1 \text{ since } \sigma(g)>0}$$

As the gate approaches zero ($\sigma(g) \to 0$), the sigmoid derivative $\sigma(g)(1 - \sigma(g)) \to 0$ — **but the sign term remains a constant ±1**.

This means, while the exact gradient vanishes, the **L1 loss itself still applies a constant directional pressure** at every step: Adam sees a non-zero gradient direction at all times, unlike L2 where the force truly vanishes.

### L1 vs L2 — Why L1 Wins for Pruning

| Property | L1 Regularisation | L2 Regularisation |
|----------|:-----------------:|:-----------------:|
| Gradient magnitude near zero | Effectively **constant** (sign term) | **Vanishes continuously** |
| Force on small weights | Maintains constant directional pressure | Becomes negligible |
| Resulting sparsity | **Hard zeros** (truly pruned) | Near-zero but rarely zero |
| Ideal for pruning? | ✅ **Yes** | ❌ No |
| Analogy | LASSO regression | Ridge regression |

> **The key metaphor**: L2 regularisation is like a rubber band — the closer a gate gets to zero, the weaker the pull. L1 regularisation is like a **constant wind** — it pushes with the same force regardless of position, able to carry gates all the way to zero.

### Why Sigmoid Gates Amplify This Effect

Using $\sigma(\text{gate\_score})$ instead of raw scores adds a critical second advantage: the sigmoid output is **bounded in $(0, 1)$**, creating two natural attractors:

- **Pruned state**: $\sigma(g) \to 0$ — weight connection disabled → L1 keeps pushing here
- **Active state**: $\sigma(g) \to 1$ — weight preserved → task gradient holds it here

The competition between the task gradient (pulling important gates to 1) and the L1 pressure (pushing all gates to 0) produces a **bimodal gate distribution** after training:
- 🔴 A sharp **spike at 0** — pruned connections
- 🔵 A broad **bump near 1** — active connections

This is exactly what the log-scale histogram reveals.

---

## 📊 Results

> *Note: Expected results based on the 5-layer FFN architecture with 30-epoch training on CIFAR-10. Exact numbers depend on hardware and random seed.*

| λ | Test Accuracy (%) | Sparsity (%) | Interpretation |
|---|:-:|:-:|---|
| `0.0001` | **~56–58** | ~12–18 | Low regularisation — high accuracy, low sparsity |
| `0.001`  | ~52–55 | ~35–50 | **Sweet spot** — balanced compression/accuracy |
| `0.01`   | ~42–48 | ~65–80 | Aggressive pruning — high sparsity, accuracy drops |

**Key Observations:**

1. **Monotonic sparsity increase**: Higher λ → more gate connections pushed to zero. The L1 pressure scales linearly with λ.
2. **Accuracy–sparsity frontier**: The three operating points trace a compression Pareto front. `λ=0.001` is the practical sweet spot.
3. **Not all accuracy lost through pruning**: At `λ=0.001`, ~40–50% of weights are pruned with only a ~3–5% accuracy drop — demonstrating that most weights are redundant.

---

## 🗂️ Output Files

After running `python self_pruning_nn.py`, the following files are produced:

| File | Description |
|------|-------------|
| `checkpoint_lambda_0.0001.pt` | Best model checkpoint for λ=0.0001 |
| `checkpoint_lambda_0.0010.pt` | Best model checkpoint for λ=0.001  |
| `checkpoint_lambda_0.0100.pt` | Best model checkpoint for λ=0.01   |
| `gate_histogram_best.png` | Log-scale gate histogram — best model |
| `gate_histogram_lambda_*.png` | Histograms for every λ (3 files) |
| `training_curves_lambda_*.png` | 2×2 training curve panels per λ |
| `acc_vs_sparsity.png` | Accuracy vs. Sparsity scatter plot |

---

## 📈 Visualisation Deep-Dive

### Gate Value Histogram (Log-Scale)

```python
# From self_pruning_nn.py → plot_gate_histogram()

gate_values = model.get_all_gate_values().numpy()

fig, ax = plt.subplots(figsize=(10, 6))
n, bins, patches = ax.hist(gate_values, bins=100, color="#4C72B0", ...)

# ← Colour pruned bins red for instant visual clarity
for patch, left in zip(patches, bins[:-1]):
    if left < 1e-2:
        patch.set_facecolor("#E74C3C")

ax.set_yscale("log")   # ← CRITICAL: log scale makes the spike 10×–100× taller
ax.axvline(x=1e-2, color="crimson", linestyle="--", label="Prune threshold τ=0.01")
```

**Why log-scale?** The zero-spike bin typically contains **10×–100× more values** than any other bin. On a linear y-axis, the rest of the histogram would appear visually flat — the spike would look unremarkable. Log-scale reveals the full **bimodal structure** clearly:

| Feature | What it Shows |
|---------|---------------|
| 🔴 Red spike at 0 | Pruned connections — gate driven to near-zero by L1 |
| 🔵 Blue bump near 1 | Active connections — task gradient held them open |
| 📏 Threshold line at τ=0.01 | Boundary used in `compute_sparsity()` |

### Sparsity Metric

A weight connection is **pruned** when:

$$\sigma(\text{gate\_score}) < \tau = 10^{-2}$$

```python
def compute_sparsity(model, threshold=1e-2):
    gate_values = model.get_all_gate_values()           # flat tensor, ∈ (0, 1)
    pruned = (gate_values < threshold).sum().item()
    return pruned / gate_values.numel()                 # fraction ∈ [0, 1]
```

---

## 🔧 Training Configuration

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Optimiser | Adam | Adaptive learning rates for stable gate training |
| Learning rate | 1e-3 | Standard Adam default; effective for gates + weights |
| LR schedule | Cosine Annealing | Smooth decay; avoids oscillations near convergence |
| Gradient clipping | max_norm=5.0 | Prevents exploding gradients when many gates are near 0 |
| Batch size | 256 | Balances VRAM usage and gradient quality |
| Epochs | 30 | Sufficient for gate distribution to converge visibly |
| λ values swept | 0.0001, 0.001, 0.01 | Three orders of magnitude for clear Pareto tracing |
| Sparsity threshold | 1e-2 | Matches the specification; effectively 0 in practice |
| Data augmentation | RandomCrop(32,4) + HFlip + ColorJitter | Standard CIFAR-10 augmentations |
| Gate initialisation | gate_scores = 0 → sigmoid(0) = 0.5 | Neutral start; equal probability of pruning or keeping |

---

## 💡 Design Decisions & Trade-offs

### Why gate_scores initialised to zero?

`sigmoid(0) = 0.5` gives a perfectly **neutral starting mask** — every weight is initially half-active. If we initialised gate_scores to large positive values, all gates would start near 1 (active) and the L1 force would need many epochs to overcome them. Zero-init creates a balanced starting point where the task loss and L1 penalty fight from equal footing.

### Why Kaiming init for weights but zeros for gates?

Weight initialisation affects **signal propagation** at depth. Kaiming uniform ensures that activations neither vanish nor explode at initialisation, enabling gradient flow through the deep network. `gate_scores` are separate logits that only modulate weights — they don't need to preserve signal statistics.

### Why BatchNorm alongside gate sparsity?

When many gates are near 0, the effective fan-in of a layer shrinks dynamically. Without normalisation, the downstream layers would see inconsistent activation scales throughout training. BatchNorm **decouples the gate sparsity from the activation scale**, keeping training stable even at 60%+ sparsity.

---

## 🔭 Future Scope — Production Deployment with FastAPI

The included `inference_api.py` provides a **fully working FastAPI server** (not just a snippet) to demonstrate production readiness:

```bash
# Start the inference server
uvicorn inference_api:app --reload --host 0.0.0.0 --port 8000

# Classify an image
curl -X POST http://localhost:8000/predict -F "file=@cat.jpg"

# Check server health
curl http://localhost:8000/health

# View operational metrics
curl http://localhost:8000/metrics

# Interactive API documentation
open http://localhost:8000/docs
```

**Example prediction response:**
```json
{
  "filename": "cat.jpg",
  "predictions": [
    {"rank": 1, "class": "cat",        "confidence": 0.743},
    {"rank": 2, "class": "dog",        "confidence": 0.118},
    {"rank": 3, "class": "deer",       "confidence": 0.042}
  ],
  "inference_time_ms": 3.2,
  "model_sparsity_pct": 41.7,
  "model_lambda": 0.0001
}
```

**Why this matters for Tredence's use case:**

| Concern | Solution in `inference_api.py` |
|---------|-------------------------------|
| **Latency** | Pruned model (~40–70% fewer active weights) → faster matrix multiplications |
| **Concurrency** | `async def predict` — FastAPI's event loop handles bursts without blocking |
| **Observability** | `/health` (liveness) + `/metrics` (request counts, error rate, sparsity) |
| **Model loading** | Loaded **once at startup** via `@app.on_event("startup")` — not per-request |
| **Error handling** | Graceful `HTTP 400 / 500 / 503` with descriptive messages |
| **Containerisation** | Fewer active weights → smaller serialised model → smaller Docker image |
| **Horizontal scaling** | Stateless API — multiple replicas behind a load balancer share no state |

**Roadmap to production:**
1. Containerise with `Dockerfile` (base: `python:3.11-slim`)
2. Add Redis-backed request queue for batch inference at scale
3. Export model to ONNX for runtime-agnostic deployment
4. Add Prometheus `/metrics` scraping for Grafana dashboards
5. A/B test different λ checkpoints with canary deployments

---

## 📚 References

1. Han, S. et al. (2015). *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS. [arXiv:1506.02626](https://arxiv.org/abs/1506.02626)
2. Tibshirani, R. (1996). *Regression Shrinkage and Selection via the Lasso.* Journal of the Royal Statistical Society, Series B.
3. Louizos, C. et al. (2018). *Learning Sparse Neural Networks through L0 Regularization.* ICLR. [arXiv:1712.01312](https://arxiv.org/abs/1712.01312)
4. Frankle, J. & Carlin, M. (2019). *The Lottery Ticket Hypothesis.* ICLR. [arXiv:1803.03635](https://arxiv.org/abs/1803.03635)
5. PyTorch Documentation – `torch.nn.functional.linear`. [docs.pytorch.org](https://pytorch.org/docs/stable/generated/torch.nn.functional.linear.html)

---

## 📄 License

MIT © Anubhav Rawat, 2026
