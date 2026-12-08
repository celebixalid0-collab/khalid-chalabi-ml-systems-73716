"""Convolutional vision classifier for Lab 03 & Lab 06 (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import torch
import torch.nn as nn


class KhalidConvNet(nn.Module):
    """Two-stage 2D CNN: Conv(1->16)->Pool -> Conv(16->32)->Pool -> Linear(1568->10)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
