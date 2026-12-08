"""Patch-based self-attention classifier for Lab 03 (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import torch
import torch.nn as nn


class KhalidTransformerClassifier(nn.Module):
    """Splits 28x28 images into 16 non-overlapping 7x7 patches and applies 2 encoder blocks."""

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 7,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (28 // patch_size) ** 2
        patch_dim = in_channels * patch_size * patch_size

        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, embed_dim) * 0.02)
        encoder_block = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=128,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_block, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        p = self.patch_size
        patches = x.unfold(2, p, p).unfold(3, p, p).contiguous()
        tokens = self.patch_proj(patches.view(batch_size, self.num_patches, -1)) + self.pos_embed
        encoded = self.transformer(tokens)
        return self.fc(encoded.mean(dim=1))
