"""Two-hidden-layer NumPy MLP model (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import numpy as np

from src.layers import AffineLayer, CrossEntropyWithSoftmax, ReLULayer


class KhalidDigitsMLP:
    """64 -> W -> W -> 10 feedforward network implemented solely in NumPy."""

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 16,
        output_dim: int = 10,
        weight_scale: float = 0.01,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.fc1 = AffineLayer(input_dim, hidden_dim, weight_scale)
        self.act1 = ReLULayer()
        self.fc2 = AffineLayer(hidden_dim, hidden_dim, weight_scale)
        self.act2 = ReLULayer()
        self.fc3 = AffineLayer(hidden_dim, output_dim, weight_scale)
        self.criterion = CrossEntropyWithSoftmax()

    def forward(self, X: np.ndarray, Y: np.ndarray | None = None):
        h1 = self.act1.forward(self.fc1.forward(X))
        h2 = self.act2.forward(self.fc2.forward(h1))
        logits = self.fc3.forward(h2)

        if Y is not None:
            loss = self.criterion.forward(logits, Y)
            return logits, self.criterion.probs, loss

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        return logits, probs

    def backward(self) -> np.ndarray:
        grad = self.criterion.backward()
        grad = self.fc3.backward(grad)
        grad = self.act2.backward(grad)
        grad = self.fc2.backward(grad)
        grad = self.act1.backward(grad)
        return self.fc1.backward(grad)

    def step(self, lr: float) -> None:
        self.fc1.step(lr)
        self.fc2.step(lr)
        self.fc3.step(lr)

    def evaluate(self, X: np.ndarray, Y_onehot: np.ndarray) -> tuple[float, float]:
        _, probs, loss = self.forward(X, Y_onehot)
        acc = float(np.mean(np.argmax(probs, axis=1) == np.argmax(Y_onehot, axis=1)))
        return loss, acc


TwoHiddenLayerMLP = KhalidDigitsMLP
