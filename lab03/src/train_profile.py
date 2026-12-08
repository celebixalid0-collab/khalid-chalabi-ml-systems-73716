"""Architecture profiling, Fashion-MNIST training, and diagram generation for Lab 03 (Khalid Chalabi, 73716)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import Compose, Normalize, ToTensor

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.convnet import KhalidConvNet
from models.feedforward import KhalidDensePerceptron
from models.profiling import profile_model_efficiency
from models.transformer import KhalidTransformerClassifier

SEED = 42
RESULTS_DIR = REPO_ROOT / "lab03" / "results"
DATA_ROOT = Path(os.environ.get("FASHION_MNIST_ROOT", REPO_ROOT / "data" / "fashion-mnist"))


def build_loaders():
    transform = Compose([ToTensor(), Normalize((0.2860,), (0.3530,))])
    full_train = FashionMNIST(root=DATA_ROOT, train=True, download=True, transform=transform)
    test_set = FashionMNIST(root=DATA_ROOT, train=False, download=True, transform=transform)

    gen = torch.Generator().manual_seed(SEED)
    train_split, val_split = random_split(full_train, [55000, 5000], generator=gen)
    train_loader = DataLoader(train_split, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_split, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader


@torch.inference_mode()
def evaluate_accuracy(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum())
        total += len(labels)
    return correct / max(1, total)


def train_five_epochs(model: nn.Module, train_loader: DataLoader, epochs: int = 5) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()


def render_tradeoff_plots(metrics: dict, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {"MLP": "#1b4965", "CNN": "#2a9d8f", "Attention": "#ca6702"}
    markers = {"MLP": "o", "CNN": "s", "Attention": "^"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=220)
    for label, row in metrics.items():
        if label == "student":
            continue
        acc_pct = row["test_accuracy"] * 100.0
        ax1.scatter(row["parameters"] / 1e3, acc_pct, s=130, color=colors[label], marker=markers[label], zorder=4)
        ax1.annotate(
            f"{label} ({row['parameters']:,})",
            (row["parameters"] / 1e3, acc_pct),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=9,
        )
        ax2.scatter(row["median_latency_b1_ms"], acc_pct, s=130, color=colors[label], marker=markers[label], zorder=4)
        ax2.annotate(
            f"{label} ({row['median_latency_b1_ms']:.3f} ms)",
            (row["median_latency_b1_ms"], acc_pct),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax1.set_title("Accuracy vs. Parameter Capacity", fontweight="bold")
    ax1.set_xlabel("Parameters (Thousands)")
    ax1.set_ylabel("Fashion-MNIST Test Accuracy (%)")
    ax2.set_title("Accuracy vs. Single-Sample Latency", fontweight="bold")
    ax2.set_xlabel("Median Inference Latency, b=1 (ms)")
    ax2.set_ylabel("Fashion-MNIST Test Accuracy (%)")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Khalid Chalabi (73716) — Lab 03: Architecture Efficiency Frontier", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def render_flops_diagram(out_path: Path) -> None:
    """Generate a clean mathematical derivation reference sheet matching the actual Lab 03 models."""
    fig, ax = plt.subplots(figsize=(13, 8.2), dpi=220)
    ax.set_facecolor("#fbfbf8")
    fig.patch.set_facecolor("#fbfbf8")
    ax.axis("off")

    ax.text(
        0.02,
        0.96,
        "Lab 03 Analytical Parameter & FLOP Derivation Sheet  |  Khalid Chalabi (ID: 73716)",
        fontsize=14,
        fontweight="bold",
        color="#1b4965",
        va="top",
    )
    ax.text(
        0.02,
        0.92,
        "Convention: 1 Multiply-Accumulate (MAC) = 2 FLOPs  |  Input Tensor: (B, 1, 28, 28)",
        fontsize=10.5,
        color="#4a5568",
        va="top",
    )

    cards = [
        (
            0.02,
            0.50,
            0.46,
            0.38,
            "#1b4965",
            "1. KhalidDensePerceptron (MLP)",
            "Architecture: 784 -> 256 -> 128 -> 10\n"
            "• Linear 1 (784 -> 256):\n"
            "    Params = 784 × 256 + 256 = 200,960\n"
            "    FLOPs  = 2 × 784 × 256 = 401,408\n"
            "• Linear 2 (256 -> 128):\n"
            "    Params = 256 × 128 + 128 = 32,896\n"
            "    FLOPs  = 2 × 256 × 128 = 65,536\n"
            "• Linear 3 (128 -> 10):\n"
            "    Params = 128 × 10 + 10 = 1,290\n"
            "    FLOPs  = 2 × 128 × 10 = 2,560\n"
            "Total Params: 235,146  |  Total FLOPs: 469,504",
        ),
        (
            0.52,
            0.50,
            0.46,
            0.38,
            "#2a9d8f",
            "2. KhalidConvNet (2D CNN)",
            "Formula: FLOPs = 2 × H_out × W_out × C_in × C_out × K_h × K_w\n"
            "• Conv1 (1 -> 16, k=3, pad=1, 28×28):\n"
            "    Params = (1 × 3 × 3 × 16) + 16 = 160\n"
            "    FLOPs  = 2 × 28 × 28 × 1 × 16 × 9 = 225,792\n"
            "• MaxPool2d(2×2): 28×28 -> 14×14 (0 params)\n"
            "• Conv2 (16 -> 32, k=3, pad=1, 14×14):\n"
            "    Params = (16 × 3 × 3 × 32) + 32 = 4,640\n"
            "    FLOPs  = 2 × 14 × 14 × 16 × 32 × 9 = 1,806,336\n"
            "• MaxPool2d(2×2) -> Flatten(1568) -> Linear(1568 -> 10):\n"
            "    Params = 15,690  |  FLOPs = 31,360\n"
            "Total Params: 20,490  |  Total FLOPs: 2,063,488",
        ),
        (
            0.02,
            0.06,
            0.96,
            0.38,
            "#ca6702",
            "3. KhalidTransformerClassifier (Patch-7 Vision Transformer)",
            "Tokenization: 28×28 image split into S = (28/7)² = 16 patches of dimension P = 49, projected to D = 64\n"
            "• Patch Projection (49 -> 64) + PosEmbed (16 × 64):\n"
            "    Params = (49 × 64 + 64) + 1,024 = 4,224   |   Proj FLOPs = 2 × 16 × 49 × 64 = 100,352\n"
            "• Per Transformer Encoder Block (2 blocks total, H=4 heads, d_k=16, FFN=128):\n"
            "    QKV Projections: FLOPs = 3 × (2 × S × D × D) = 3 × (2 × 16 × 64 × 64) = 393,216\n"
            "    Attention Scores (Q·K^T) & Value Mix (A·V): 2 × (2 × S² × D) = 2 × (2 × 256 × 64) = 65,536\n"
            "    Output Proj + FFN (64 -> 128 -> 64): 2 × 16 × 64² + 2 × (2 × 16 × 64 × 128) = 393,216\n"
            "• Mean Pool + Classifier (64 -> 10): Params = 650  |  FLOPs = 1,280\n"
            "Total Params: 71,818  |  Total thop-measured MACs: 591,488 (1,182,976 FLOPs)",
        ),
    ]

    for x, y, w, h, border, title, body in cards:
        rect = plt.Rectangle((x, y), w, h, facecolor="#ffffff", edgecolor=border, linewidth=2.0)
        ax.add_patch(rect)
        ax.text(x + 0.015, y + h - 0.03, title, fontsize=11.5, fontweight="bold", color=border, va="top")
        ax.text(x + 0.015, y + h - 0.08, body, fontsize=9.4, family="monospace", color="#1a202c", va="top", linespacing=1.42)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run() -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader = build_loaders()

    models = {
        "MLP": KhalidDensePerceptron(),
        "CNN": KhalidConvNet(),
        "Attention": KhalidTransformerClassifier(),
    }

    metrics: dict = {"student": "Khalid Chalabi (73716)"}
    for label, model in models.items():
        print(f"[Lab 03] Profiling & training {label} ({model.__class__.__name__})...")
        prof = profile_model_efficiency(model)
        train_five_epochs(model, train_loader, epochs=5)
        val_acc = evaluate_accuracy(model, val_loader)
        test_acc = evaluate_accuracy(model, test_loader)
        metrics[label] = {
            **prof,
            "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
        }
        print(
            f"  {label}: params={prof['parameters']:,} | macs={prof['thop_macs']:,} | "
            f"b1={prof['median_latency_b1_ms']:.3f} ms | b128={prof['median_latency_b128_ms']:.2f} ms | "
            f"test_acc={test_acc*100:.2f}%"
        )

    (RESULTS_DIR / "profiling_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    render_tradeoff_plots(metrics, RESULTS_DIR / "tradeoff_plots.png")
    render_flops_diagram(RESULTS_DIR / "flops_derivation_diagram.png")
    print(f"[Lab 03] Artifacts written to {RESULTS_DIR}")


if __name__ == "__main__":
    run()
