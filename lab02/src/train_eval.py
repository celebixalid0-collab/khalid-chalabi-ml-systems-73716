"""Training, gradient verification, and grid evaluation for Lab 02 (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from src.benchmark import benchmark_forward_backward_timing
from src.gradient_check import perform_numerical_gradient_check
from src.network import KhalidDigitsMLP

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOG = logging.getLogger("lab02")


def load_digits_split(seed: int = 42):
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target
    Y = np.eye(10, dtype=np.float64)[y]
    return train_test_split(X, Y, test_size=0.30, random_state=seed, stratify=y)


def fit_sgd(
    model: KhalidDigitsMLP,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.01,
) -> dict:
    n = X_train.shape[0]
    train_losses, test_losses, test_accs = [], [], []

    for _ in range(epochs):
        perm = np.random.permutation(n)
        X_shuf, Y_shuf = X_train[perm], Y_train[perm]
        loss_sum = 0.0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb, yb = X_shuf[start:end], Y_shuf[start:end]
            _, _, batch_loss = model.forward(xb, yb)
            loss_sum += batch_loss * (end - start)
            model.backward()
            model.step(lr)

        test_loss, test_acc = model.evaluate(X_test, Y_test)
        train_losses.append(loss_sum / n)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

    return {
        "train_losses": train_losses,
        "test_losses": test_losses,
        "test_accuracies": test_accs,
        "final_test_accuracy": test_accs[-1],
    }


def main() -> None:
    results_dir = LAB_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_test, Y_train, Y_test = load_digits_split(seed=42)

    np.random.seed(42)
    probe_net = KhalidDigitsMLP(input_dim=64, hidden_dim=16, output_dim=10)
    _, probs, init_loss = probe_net.forward(X_train[:32], Y_train[:32])
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert abs(init_loss - np.log(10)) < 0.05
    LOG.info("Initial untrained loss: %.6f (ln(10)=%.6f)", init_loss, np.log(10))

    grad_check = perform_numerical_gradient_check(probe_net, X_train[:32], Y_train[:32], eps=1e-5, num_checks=10)
    timing = benchmark_forward_backward_timing(probe_net, X_train[:32], Y_train[:32], num_runs=100)

    learning_rates = [0.001, 0.01, 0.1]
    widths = [16, 64]
    palette = {0.001: "#3d5a80", 0.01: "#ee6c4d", 0.1: "#0a9396"}

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220, sharey=True)
    grid_results = {}

    for ax, width in zip(axes, widths):
        for lr in learning_rates:
            np.random.seed(42)
            net = KhalidDigitsMLP(input_dim=64, hidden_dim=width, output_dim=10, weight_scale=0.01)
            hist = fit_sgd(net, X_train, Y_train, X_test, Y_test, epochs=50, batch_size=32, lr=lr)
            key = f"W{width}_lr{lr}"
            grid_results[key] = {
                "width": width,
                "learning_rate": lr,
                "final_train_loss": float(hist["train_losses"][-1]),
                "final_test_loss": float(hist["test_losses"][-1]),
                "final_test_accuracy": float(hist["final_test_accuracy"]),
            }
            epochs_x = range(1, 51)
            color = palette[lr]
            ax.plot(epochs_x, hist["train_losses"], color=color, lw=2.1, label=f"Train lr={lr}")
            ax.plot(epochs_x, hist["test_losses"], color=color, lw=1.6, ls=":", alpha=0.9, label=f"Test lr={lr}")

        ax.set_title(f"Hidden Width W = {width}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, fontsize=8.5, ncol=2)

    axes[0].set_ylabel("Cross-Entropy Loss")
    fig.suptitle("Khalid Chalabi (73716) — Lab 02: Pure-NumPy MLP Convergence", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(results_dir / "loss_curves.png")
    plt.close(fig)

    payload = {
        "student": "Khalid Chalabi (73716)",
        "initial_untrained_loss": float(init_loss),
        "gradient_check": grad_check,
        "timing_benchmark": timing,
        "experiments": grid_results,
    }
    (results_dir / "experiment_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOG.info("Saved Lab 02 summary and convergence plot.")


if __name__ == "__main__":
    main()
