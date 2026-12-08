"""Pure-NumPy neural network primitives for Lab 02 (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import numpy as np


class AffineLayer:
    """Linear transformation Z = X @ W + b with cached input activations."""

    def __init__(self, in_dim: int, out_dim: int, init_std: float = 0.01) -> None:
        self.W = np.random.normal(0.0, init_std, size=(in_dim, out_dim))
        self.b = np.zeros(out_dim, dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cached_x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cached_x = x
        return x @ self.W + self.b

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.dW = self._cached_x.T @ grad_out
        self.db = np.sum(grad_out, axis=0)
        return grad_out @ self.W.T

    def step(self, lr: float) -> None:
        self.W -= lr * self.dW
        self.b -= lr * self.db


class ReLULayer:
    """Element-wise rectified linear unit max(0, z)."""

    def __init__(self) -> None:
        self._mask: np.ndarray | None = None

    def forward(self, z: np.ndarray) -> np.ndarray:
        self._mask = z > 0.0
        return np.where(self._mask, z, 0.0)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        return grad_out * self._mask


class CrossEntropyWithSoftmax:
    """Log-sum-exp stabilized softmax coupled with multi-class cross-entropy."""

    def __init__(self, eps: float = 1e-15) -> None:
        self.eps = eps
        self.probs: np.ndarray | None = None
        self._targets: np.ndarray | None = None

    def forward(self, logits: np.ndarray, one_hot_targets: np.ndarray) -> float:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        self.probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        self._targets = one_hot_targets

        row_sums = np.sum(self.probs, axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise AssertionError("Softmax row sums deviated beyond 1e-6 tolerance.")

        n = logits.shape[0]
        return float(-np.sum(one_hot_targets * np.log(self.probs + self.eps)) / n)

    def backward(self) -> np.ndarray:
        n = self._targets.shape[0]
        return (self.probs - self._targets) / n


# Aliases kept for readability across modules
DenseLayer = AffineLayer
ReLUActivation = ReLULayer
SoftmaxCrossEntropy = CrossEntropyWithSoftmax
