"""Khalid Chalabi (73716) — Modular Neural Architecture Definitions."""

from models.convnet import KhalidConvNet
from models.feedforward import KhalidDensePerceptron
from models.transformer import KhalidTransformerClassifier

__all__ = [
    "KhalidDensePerceptron",
    "KhalidConvNet",
    "KhalidTransformerClassifier",
]
