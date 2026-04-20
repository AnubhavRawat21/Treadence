"""
Self-Pruning Neural Network for CIFAR-10
=========================================
Author  : Anubhav Rawat
Task    : Tredence AI Engineering Internship – Technical Case Study
Date    : 2026-04-20

Description
-----------
Implements a feed-forward neural network with learnable gate scores that
prune themselves during training via L1 regularisation on sigmoid-activated
gates.  Three λ values (0.0001, 0.001, 0.01) are swept automatically and
results are logged, tabulated, and saved.

Key Components
--------------
* PrunableLinear  – custom nn.Module with gate_scores as parameters
* SelfPruningNet  – deep FFN built from PrunableLinear layers
* total_loss      – CrossEntropy + λ * L1_Norm(all_gates)
* train / evaluate / compute_sparsity helpers
* experiment sweep over λ values with auto GPU/CPU placement

Usage
-----
    python self_pruning_nn.py              # full 30-epoch sweep
    python self_pruning_nn.py --dry-run   # 1-epoch smoke test (no GPU needed)
"""

import argparse
import logging
import math
import os
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe in script / headless envs
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Global hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 256
NUM_EPOCHS: int = 30
LEARNING_RATE: float = 1e-3
SPARSITY_THRESHOLD: float = 1e-2          # gate value < 1e-2 → pruned
LAMBDA_VALUES: List[float] = [0.0001, 0.001, 0.01]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

# ---------------------------------------------------------------------------
# Device selection (GPU > CPU, automatic)
# ---------------------------------------------------------------------------
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", DEVICE)

# ---------------------------------------------------------------------------
# DataLoader workers — Windows multiprocessing requires num_workers=0 unless
# the script is guarded by  if __name__ == "__main__"  (which it is).
# We keep num_workers=2 on Unix/Mac and fall back to 0 on Windows to avoid
# the "BrokenPipeError" / "RuntimeError: context has already been set" issue.
# ---------------------------------------------------------------------------
_NUM_WORKERS: int = 0 if os.name == "nt" else 2


# ===========================================================================
# 1. PrunableLinear – custom linear layer with learnable gate scores
# ===========================================================================

class PrunableLinear(nn.Module):
    """A linear layer whose weights are gated by learnable sigmoid scores.

    Instead of a plain weight matrix **W**, effective weights are computed as::

        W_eff = sigmoid(gate_scores) ⊙ W

    The ``gate_scores`` tensor has the *same shape* as the weight matrix
    ``(out_features, in_features)`` and is registered as a trainable
    ``nn.Parameter``.  When the L1 norm of ``sigmoid(gate_scores)`` is added
    to the loss, Adam is incentivised to push gate values toward 0, effectively
    pruning the corresponding weight connections.

    The linear operation is implemented **manually** via ``F.linear`` —
    no ``nn.Linear`` is used internally, giving full control over ``W_eff``.

    Args:
        in_features  : Number of input features.
        out_features : Number of output features.
        bias         : Whether to add a learnable bias term. Default: ``True``.

    Attributes:
        weight      : Learnable weight matrix ``(out_features, in_features)``.
        gate_scores : Learnable gate logits, same shape as ``weight``.
        bias        : Optional bias vector ``(out_features,)``.

    Examples:
        >>> layer = PrunableLinear(128, 64)
        >>> x = torch.randn(32, 128)
        >>> out = layer(x)          # shape: (32, 64)
        >>> out.shape
        torch.Size([32, 64])
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # ---- Weight matrix ------------------------------------------------
        # Initialised with Kaiming uniform (same default as nn.Linear) for
        # stable gradient flow at the start of training.
        self.weight: nn.Parameter = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # ---- Gate scores --------------------------------------------------
        # Same shape as weight.  Initialised to 0 so that sigmoid(0) = 0.5,
        # giving a *neutral* starting mask — neither fully open nor fully closed.
        # The optimiser will then learn which gates to open (→ 1) or close (→ 0).
        self.gate_scores: nn.Parameter = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        # ---- Bias ---------------------------------------------------------
        if bias:
            self.bias: nn.Parameter = nn.Parameter(torch.zeros(out_features))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gated weights.

        Steps:

            1. Compute continuous mask :math:`m = \\sigma(\\text{gate\\_scores}) \\in (0,1)`
            2. Apply element-wise gate :math:`W_{\\text{eff}} = m \\odot W`
            3. Manual linear operation :math:`\\text{out} = F.\\text{linear}(x, W_{\\text{eff}}, b)`

        Args:
            x: Input tensor of shape ``(batch_size, in_features)``.

        Returns:
            Output tensor of shape ``(batch_size, out_features)``.
        """
        mask: torch.Tensor  = torch.sigmoid(self.gate_scores)   # (out, in)  ∈ (0, 1)
        w_eff: torch.Tensor = mask * self.weight                 # element-wise gate
        return F.linear(x, w_eff, self.bias)                     # manual — no nn.Linear

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# ===========================================================================
# 2. SelfPruningNet – full network built from PrunableLinear layers
# ===========================================================================

class SelfPruningNet(nn.Module):
    """Deep feed-forward network for CIFAR-10 classification using PrunableLinear.

    Architecture (input: 3 × 32 × 32 = 3072 features after flatten)::

        Flatten
         → PrunableLinear(3072 → 1024) → BatchNorm1d(1024) → ReLU → Dropout(0.3)
         → PrunableLinear(1024 →  512) → BatchNorm1d( 512) → ReLU → Dropout(0.3)
         → PrunableLinear( 512 →  256) → BatchNorm1d( 256) → ReLU → Dropout(0.3)
         → PrunableLinear( 256 →  128) → BatchNorm1d( 128) → ReLU
         → PrunableLinear( 128 →   10)  [logits]

    A deep FFN (rather than CNN) is used intentionally so that the total number
    of gate parameters is large (~4 M), making the sparsity patterns dramatic
    and easy to visualise.

    BatchNorm and Dropout complement the gate-sparsity loss: BN stabilises
    training when many gates are near zero; Dropout prevents co-adaptation
    of surviving connections.
    """

    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()

        self.fc1   = PrunableLinear(3072, 1024)
        self.bn1   = nn.BatchNorm1d(1024)
        self.drop1 = nn.Dropout(0.3)

        self.fc2   = PrunableLinear(1024, 512)
        self.bn2   = nn.BatchNorm1d(512)
        self.drop2 = nn.Dropout(0.3)

        self.fc3   = PrunableLinear(512, 256)
        self.bn3   = nn.BatchNorm1d(256)
        self.drop3 = nn.Dropout(0.3)

        self.fc4   = PrunableLinear(256, 128)
        self.bn4   = nn.BatchNorm1d(128)

        self.fc5   = PrunableLinear(128, 10)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all gated layers.

        Args:
            x: Input tensor of shape ``(B, 3, 32, 32)`` (CIFAR-10 images).

        Returns:
            Logits tensor of shape ``(B, 10)``.
        """
        x = self.flatten(x)

        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        x = self.drop3(F.relu(self.bn3(self.fc3(x))))
        x = F.relu(self.bn4(self.fc4(x)))
        x = self.fc5(x)
        return x

    # ------------------------------------------------------------------
    def get_all_gate_scores(self) -> List[torch.Tensor]:
        """Return a list of raw ``gate_scores`` tensors from every PrunableLinear.

        These are the *pre-sigmoid* logits.  Used to compute the L1 penalty.

        Returns:
            List of ``gate_scores`` parameter tensors (one per PrunableLinear layer).
        """
        return [
            module.gate_scores
            for module in self.modules()
            if isinstance(module, PrunableLinear)
        ]

    # ------------------------------------------------------------------
    def get_all_gate_values(self) -> torch.Tensor:
        """Return all sigmoid-activated gate values as a single flat 1-D tensor.

        Gate values are in ``(0, 1)``.  Useful for sparsity calculation and
        histogram plotting.

        Returns:
            1-D float tensor of gate values on CPU.
        """
        return torch.cat([
            torch.sigmoid(module.gate_scores).detach().cpu().flatten()
            for module in self.modules()
            if isinstance(module, PrunableLinear)
        ])

    # ------------------------------------------------------------------
    def count_parameters(self) -> Dict[str, int]:
        """Return total and gate parameter counts for profiling.

        Returns:
            Dict with keys ``total``, ``gate``, ``weight``, ``other``.
        """
        total = gate = weight = 0
        for name, p in self.named_parameters():
            n = p.numel()
            total += n
            if "gate_scores" in name:
                gate += n
            elif "weight" in name:
                weight += n
        return {"total": total, "gate": gate, "weight": weight, "other": total - gate - weight}


# ===========================================================================
# 3. Loss function
# ===========================================================================

def total_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    model: SelfPruningNet,
    lambda_reg: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the composite loss for the self-pruning network.

    .. math::

        \\mathcal{L}_{\\text{total}} = \\mathcal{L}_{\\text{CE}}(\\hat{y}, y)
        + \\lambda \\sum_{\\ell} \\|\\sigma(\\mathbf{G}^{\\ell})\\|_1

    The L1 norm on sigmoid-activated gate scores applies a **constant**
    gradient pressure (magnitude = 1) that drives unimportant gates to zero,
    unlike L2 whose gradient vanishes as the gate shrinks.

    Args:
        logits     : Raw model outputs, shape ``(B, num_classes)``.
        targets    : Ground-truth class indices, shape ``(B,)``.
        model      : The SelfPruningNet instance (provides gate scores).
        lambda_reg : Regularisation strength λ ≥ 0.

    Returns:
        Tuple ``(total_loss, ce_loss, reg_loss)`` — all scalar tensors on DEVICE.
    """
    ce_loss: torch.Tensor = F.cross_entropy(logits, targets)

    # Accumulate L1 norm of sigmoid-activated gate scores across all layers
    reg_loss: torch.Tensor = torch.tensor(0.0, device=logits.device)
    for scores in model.get_all_gate_scores():
        # sigmoid(scores) ∈ (0, 1); .abs() is a no-op here but explicit for clarity
        reg_loss = reg_loss + torch.sigmoid(scores).abs().sum()

    loss: torch.Tensor = ce_loss + lambda_reg * reg_loss
    return loss, ce_loss, reg_loss


# ===========================================================================
# 4. Data loading
# ===========================================================================

def get_cifar10_loaders(
    batch_size: int = BATCH_SIZE,
    data_root: str = "./data",
) -> Tuple[DataLoader, DataLoader]:
    """Download (if needed) and return CIFAR-10 train/test DataLoaders.

    Training pipeline uses standard augmentations (random crop + horizontal
    flip) for better generalisation.  Test pipeline uses only normalisation.

    Args:
        batch_size : Mini-batch size for both loaders.
        data_root  : Directory to store / read the CIFAR-10 dataset.

    Returns:
        Tuple ``(train_loader, test_loader)``.
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_root, train=True,  download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform
    )

    # _NUM_WORKERS = 0 on Windows to avoid multiprocessing pitfalls
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=_NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=_NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    logger.info(
        "CIFAR-10 loaded | train=%d  test=%d  batch=%d  workers=%d",
        len(train_set), len(test_set), batch_size, _NUM_WORKERS,
    )
    return train_loader, test_loader


# ===========================================================================
# 5. Sparsity calculation
# ===========================================================================

def compute_sparsity(model: SelfPruningNet, threshold: float = SPARSITY_THRESHOLD) -> float:
    """Compute the fraction of gate connections considered 'pruned'.

    A gate is pruned when :math:`\\sigma(\\text{gate\\_score}) < \\tau`.

    Args:
        model     : A trained SelfPruningNet.
        threshold : Gate value below which a connection is considered pruned.
                    Default ``1e-2`` as specified in the requirements.

    Returns:
        Sparsity as a float in ``[0, 1]``, where 1.0 = fully pruned.
    """
    gate_values: torch.Tensor = model.get_all_gate_values()
    pruned_count: int = int((gate_values < threshold).sum().item())
    total_count: int  = gate_values.numel()
    return pruned_count / total_count


# ===========================================================================
# 6. Training & evaluation helpers
# ===========================================================================

def train_one_epoch(
    model: SelfPruningNet,
    loader: DataLoader,
    optimiser: optim.Optimizer,
    lambda_reg: float,
    epoch: int,
    num_epochs: int,
) -> Dict[str, float]:
    """Run one complete forward-backward pass over the training set.

    Args:
        model      : SelfPruningNet on DEVICE (train mode set internally).
        loader     : Training DataLoader.
        optimiser  : Adam optimiser.
        lambda_reg : Regularisation strength λ.
        epoch      : Current epoch index (1-indexed, for logging).
        num_epochs : Total epochs in this run (for log formatting).

    Returns:
        Dict with keys ``total_loss``, ``ce_loss``, ``reg_loss``, ``accuracy``.
    """
    model.train()
    running_total = running_ce = running_reg = 0.0
    correct = total_samples = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimiser.zero_grad()
        logits = model(images)
        loss, ce, reg = total_loss(logits, labels, model, lambda_reg)
        loss.backward()

        # Gradient clipping — prevents exploding gradients during gate exploration
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimiser.step()

        running_total  += loss.item()
        running_ce     += ce.item()
        running_reg    += reg.item()
        preds           = logits.argmax(dim=1)
        correct        += (preds == labels).sum().item()
        total_samples  += labels.size(0)

    n = len(loader)
    return {
        "total_loss": running_total / n,
        "ce_loss"   : running_ce    / n,
        "reg_loss"  : running_reg   / n,
        "accuracy"  : correct / total_samples,
    }


@torch.no_grad()
def evaluate(
    model: SelfPruningNet,
    loader: DataLoader,
) -> Dict[str, float]:
    """Evaluate the model on a DataLoader (no gradient computation).

    Args:
        model  : SelfPruningNet on DEVICE (eval mode set internally).
        loader : DataLoader (typically the test set).

    Returns:
        Dict with keys ``accuracy`` (float in [0,1]) and ``ce_loss`` (float).
    """
    model.eval()
    correct = total_samples = 0
    running_ce = 0.0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        running_ce   += F.cross_entropy(logits, labels).item()
        preds         = logits.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total_samples += labels.size(0)

    return {
        "accuracy": correct / total_samples,
        "ce_loss" : running_ce / len(loader),
    }


# ===========================================================================
# 7. Training curve helpers
# ===========================================================================

def _init_history() -> Dict[str, List]:
    """Return an empty history dict for tracking epoch metrics."""
    return {
        "epoch"       : [],
        "train_loss"  : [],
        "train_ce"    : [],
        "train_reg"   : [],
        "train_acc"   : [],
        "test_acc"    : [],
        "sparsity"    : [],
    }


def plot_training_curves(
    history: Dict[str, List],
    lambda_reg: float,
    save_path: str = "training_curves.png",
) -> None:
    """Save a 2×2 panel of training curves for a single λ run.

    Panels:
        - Total training loss (CE + λ·L1)
        - CE and Reg loss components
        - Train accuracy vs Test accuracy
        - Sparsity evolution over epochs

    Args:
        history    : Dict returned by a training run.
        lambda_reg : λ used (for title).
        save_path  : Output PNG path.
    """
    epochs = history["epoch"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Training Curves  |  Self-Pruning Network  |  λ = {lambda_reg:.4f}",
        fontsize=15, fontweight="bold",
    )

    # Panel 1 – Total loss
    axes[0, 0].plot(epochs, history["train_loss"], color="#3498DB", linewidth=2)
    axes[0, 0].set_title("Total Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(alpha=0.3)

    # Panel 2 – Loss components
    axes[0, 1].plot(epochs, history["train_ce"],  label="Cross-Entropy", color="#2ECC71", linewidth=2)
    axes[0, 1].plot(epochs, history["train_reg"], label="Reg (L1·λ)",    color="#E74C3C", linewidth=2)
    axes[0, 1].set_title("Loss Components")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(alpha=0.3)

    # Panel 3 – Accuracy
    axes[1, 0].plot(epochs, [a * 100 for a in history["train_acc"]], label="Train", color="#9B59B6", linewidth=2)
    axes[1, 0].plot(epochs, [a * 100 for a in history["test_acc"]],  label="Test",  color="#F39C12", linewidth=2)
    axes[1, 0].set_title("Accuracy (%)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(alpha=0.3)

    # Panel 4 – Sparsity
    axes[1, 1].plot(epochs, [s * 100 for s in history["sparsity"]], color="#1ABC9C", linewidth=2)
    axes[1, 1].set_title(f"Gate Sparsity (threshold < {SPARSITY_THRESHOLD})")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Sparsity (%)")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Training curves saved → %s", save_path)


# ===========================================================================
# 8. Single experiment run
# ===========================================================================

def run_experiment(
    lambda_reg: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    num_epochs: int = NUM_EPOCHS,
) -> Dict:
    """Train a fresh SelfPruningNet with a given λ and return final metrics.

    Training schedule:
        - Optimiser  : Adam (lr=1e-3)
        - LR Schedule: Cosine Annealing over ``num_epochs``
        - Grad clip  : max_norm=5.0
        - Best model : tracked by test accuracy; restored before final eval

    Args:
        lambda_reg   : L1 regularisation strength λ.
        train_loader : CIFAR-10 training DataLoader.
        test_loader  : CIFAR-10 test DataLoader.
        num_epochs   : Number of training epochs.

    Returns:
        Dict with keys:
            ``lambda``, ``test_accuracy``, ``sparsity``, ``best_accuracy``,
            ``train_time_s``, ``model``, ``history``.
    """
    logger.info("=" * 65)
    logger.info("Experiment  λ = %.5f  |  epochs = %d", lambda_reg, num_epochs)
    logger.info("=" * 65)

    model     = SelfPruningNet().to(DEVICE)
    optimiser = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=num_epochs)

    param_info = model.count_parameters()
    logger.info(
        "Model parameters | total=%d  gate=%d  weight=%d",
        param_info["total"], param_info["gate"], param_info["weight"],
    )

    history = _init_history()
    best_accuracy = 0.0
    best_state: Dict = {}
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimiser, lambda_reg, epoch, num_epochs
        )
        test_metrics = evaluate(model, test_loader)
        scheduler.step()

        sparsity = compute_sparsity(model)

        # Track best checkpoint
        if test_metrics["accuracy"] > best_accuracy:
            best_accuracy = test_metrics["accuracy"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Record history
        history["epoch"].append(epoch)
        history["train_loss"].append(train_metrics["total_loss"])
        history["train_ce"].append(train_metrics["ce_loss"])
        history["train_reg"].append(lambda_reg * train_metrics["reg_loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["test_acc"].append(test_metrics["accuracy"])
        history["sparsity"].append(sparsity)

        logger.info(
            "Epoch %2d/%d | Loss=%.4f (CE=%.4f Reg=%.4f) | "
            "TrainAcc=%.4f | TestAcc=%.4f | Sparsity=%.4f | LR=%.6f",
            epoch, num_epochs,
            train_metrics["total_loss"],
            train_metrics["ce_loss"],
            train_metrics["reg_loss"],
            train_metrics["accuracy"],
            test_metrics["accuracy"],
            sparsity,
            scheduler.get_last_lr()[0],
        )

    elapsed = time.time() - start_time

    # Reload the best checkpoint for final evaluation
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    final_metrics  = evaluate(model, test_loader)
    final_sparsity = compute_sparsity(model)

    logger.info(
        "FINAL λ=%.5f | BestAcc=%.4f | Sparsity=%.4f | TrainTime=%.1fs",
        lambda_reg, final_metrics["accuracy"], final_sparsity, elapsed,
    )

    # Save checkpoint
    ckpt_path = f"checkpoint_lambda_{lambda_reg:.4f}.pt"
    torch.save(
        {"model_state": best_state, "lambda": lambda_reg, "history": history},
        ckpt_path,
    )
    logger.info("Checkpoint saved → %s", ckpt_path)

    return {
        "lambda"        : lambda_reg,
        "test_accuracy" : final_metrics["accuracy"],
        "sparsity"      : final_sparsity,
        "best_accuracy" : best_accuracy,
        "train_time_s"  : elapsed,
        "model"         : model,
        "history"       : history,
    }


# ===========================================================================
# 9. Visualisation helpers
# ===========================================================================

def plot_gate_histogram(
    model: SelfPruningNet,
    lambda_reg: float,
    save_path: str = "gate_histogram.png",
) -> None:
    """Save a log-scale histogram of sigmoid gate values for the given model.

    A prominent spike at 0 indicates that many connections have been pruned.
    Log-scale y-axis makes the spike dramatically visible — it is typically
    10×–100× taller than any other bin.

    Args:
        model      : A trained SelfPruningNet.
        lambda_reg : λ used during training (shown in plot title).
        save_path  : File path to save the PNG figure.
    """
    gate_values: np.ndarray = model.get_all_gate_values().numpy()

    fig, ax = plt.subplots(figsize=(10, 6))
    n, bins, patches = ax.hist(
        gate_values, bins=100,
        color="#4C72B0", edgecolor="white", linewidth=0.4,
    )

    # Colour the spike at zero with a contrasting colour for emphasis
    for patch, left in zip(patches, bins[:-1]):
        if left < SPARSITY_THRESHOLD:
            patch.set_facecolor("#E74C3C")

    ax.set_yscale("log")   # ← core insight: log scale makes the zero-spike pop
    ax.set_xlabel("Gate Value   sigmoid(gate_score)", fontsize=13)
    ax.set_ylabel("Count (log scale)", fontsize=13)
    ax.set_title(
        f"Distribution of Gate Values  |  λ = {lambda_reg:.4f}\n"
        f"Red bars = pruned connections (gate < {SPARSITY_THRESHOLD})",
        fontsize=14,
    )
    ax.axvline(
        x=SPARSITY_THRESHOLD, color="crimson", linestyle="--",
        linewidth=1.8, label=f"Prune threshold  τ = {SPARSITY_THRESHOLD}",
    )

    sparsity = float((gate_values < SPARSITY_THRESHOLD).sum()) / len(gate_values)
    ax.text(
        0.62, 0.92,
        f"Sparsity = {sparsity * 100:.1f}%\nTotal gates = {len(gate_values):,}",
        transform=ax.transAxes, fontsize=11,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8),
    )

    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Gate histogram saved → %s  (sparsity=%.2f%%)", save_path, sparsity * 100)


def plot_accuracy_vs_sparsity(
    results: List[Dict],
    save_path: str = "acc_vs_sparsity.png",
) -> None:
    """Scatter plot of Test Accuracy vs Sparsity for all λ values.

    Args:
        results   : List of result dicts returned by ``run_experiment``.
        save_path : Output PNG path.
    """
    lambdas    = [r["lambda"]          for r in results]
    accuracies = [r["test_accuracy"] * 100 for r in results]
    sparsities = [r["sparsity"]      * 100 for r in results]

    fig, ax = plt.subplots(figsize=(9, 6))
    colours = ["#2ECC71", "#E67E22", "#E74C3C"]

    for i, (lam, acc, sp) in enumerate(zip(lambdas, accuracies, sparsities)):
        ax.scatter(
            sp, acc, s=280, color=colours[i], zorder=5,
            label=f"λ = {lam}", edgecolors="white", linewidths=1.8,
        )
        ax.annotate(
            f"  ({sp:.1f}%, {acc:.1f}%)",
            xy=(sp, acc), fontsize=9, color=colours[i],
        )

    ax.set_xlabel("Sparsity (%)", fontsize=13)
    ax.set_ylabel("Test Accuracy (%)", fontsize=13)
    ax.set_title("Accuracy vs. Sparsity Trade-off  |  Self-Pruning Network", fontsize=14)
    ax.legend(fontsize=11, title="Regularisation λ")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Accuracy vs Sparsity plot saved → %s", save_path)


def print_results_table(results: List[Dict]) -> None:
    """Print a formatted ASCII summary table of experiment results to the log.

    Args:
        results : List of result dicts from ``run_experiment``.
    """
    header = (
        f"{'λ':>10} | {'Test Acc (%)':>14} | "
        f"{'Sparsity (%)':>13} | {'Time (s)':>10}"
    )
    sep = "-" * len(header)

    logger.info("\n%s\n%s\n%s", sep, header, sep)
    for r in results:
        logger.info(
            "%10.5f | %14.2f | %13.2f | %10.1f",
            r["lambda"],
            r["test_accuracy"] * 100,
            r["sparsity"]      * 100,
            r["train_time_s"],
        )
    logger.info(sep)


# ===========================================================================
# 10. CLI argument parsing
# ===========================================================================

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed ``argparse.Namespace`` with fields:
            ``dry_run`` (bool), ``epochs`` (int), ``batch_size`` (int).

    Examples:
        Run a quick 1-epoch smoke test::

            python self_pruning_nn.py --dry-run

        Custom epoch count::

            python self_pruning_nn.py --epochs 50
    """
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network – CIFAR-10 Experiment Sweep",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run only 1 epoch per λ for a quick sanity check.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=f"Number of training epochs per λ (default: {NUM_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Mini-batch size (default: {BATCH_SIZE}).",
    )
    return parser.parse_args()


# ===========================================================================
# 11. Main entry point
# ===========================================================================

def main() -> None:
    """Orchestrate the full λ-sweep experiment.

    Steps:
        1. Parse CLI arguments.
        2. Load CIFAR-10 train/test DataLoaders.
        3. For each λ in LAMBDA_VALUES: train, evaluate, save checkpoint.
        4. Print summary results table.
        5. Plot training curves for each λ.
        6. Generate gate histogram for the *best* model (log-scale, red spikes).
        7. Generate histograms for *all* models.
        8. Generate Accuracy vs. Sparsity scatter plot.
    """
    args = parse_args()
    num_epochs  = 1 if args.dry_run else args.epochs
    batch_size  = args.batch_size

    if args.dry_run:
        logger.info("*** DRY-RUN MODE: 1 epoch per λ for smoke-testing ***")

    logger.info("Self-Pruning Neural Network – CIFAR-10 Experiment Sweep")
    logger.info("Device      : %s", DEVICE)
    logger.info("Epochs      : %d", num_epochs)
    logger.info("Batch size  : %d", batch_size)
    logger.info("λ values    : %s", LAMBDA_VALUES)
    logger.info("Threshold   : %.0e", SPARSITY_THRESHOLD)

    train_loader, test_loader = get_cifar10_loaders(batch_size=batch_size)

    all_results: List[Dict] = []
    for lam in LAMBDA_VALUES:
        result = run_experiment(lam, train_loader, test_loader, num_epochs)
        all_results.append(result)

        # Save per-λ training curves
        plot_training_curves(
            result["history"],
            lam,
            save_path=f"training_curves_lambda_{lam:.4f}.png",
        )

    # ---- Summary table ---------------------------------------------------
    print_results_table(all_results)

    # ---- Histogram for the best model (highest test accuracy) ------------
    best_result = max(all_results, key=lambda r: r["test_accuracy"])
    logger.info(
        "Best model: λ=%.5f | Acc=%.4f | Sparsity=%.4f",
        best_result["lambda"],
        best_result["test_accuracy"],
        best_result["sparsity"],
    )
    plot_gate_histogram(
        best_result["model"],
        best_result["lambda"],
        save_path="gate_histogram_best.png",
    )

    # ---- Histograms for every model ------------------------------------
    for r in all_results:
        plot_gate_histogram(
            r["model"], r["lambda"],
            save_path=f"gate_histogram_lambda_{r['lambda']:.4f}.png",
        )

    # ---- Accuracy vs Sparsity scatter plot ------------------------------
    plot_accuracy_vs_sparsity(all_results, save_path="acc_vs_sparsity.png")

    logger.info(
        "All experiments complete. "
        "Check .png figures and .pt checkpoint files in the current directory."
    )


if __name__ == "__main__":
    main()
