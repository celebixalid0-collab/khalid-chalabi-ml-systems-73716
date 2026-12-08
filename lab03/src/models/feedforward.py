"""Dense feedforward MLP baseline for Lab 03 (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import torch
import torch.nn as nn


class KhalidDensePerceptron(nn.Module):
    """Three-layer perceptron: 784 -> 256 -> 128 -> 10 with dropout(0.2)."""

    def __init__(
        self,
        in_features: int = 784,
        h1: int = 256,
        h2: int = 128,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
