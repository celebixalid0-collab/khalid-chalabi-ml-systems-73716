"""Architectural parameter, MAC, FLOP, and latency profiling helpers (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import time
import numpy as np
import torch
from thop import profile as thop_profile


def _median_latency_ms(model: torch.nn.Module, sample: torch.Tensor, warmups: int, repeats: int) -> float:
    model.eval()
    with torch.inference_mode():
        for _ in range(warmups):
            model(sample)
        timings = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            model(sample)
            timings.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.median(timings))


def profile_model_efficiency(model: torch.nn.Module) -> dict:
    """Measure trainable parameters, thop MACs/FLOPs, and b=1 / b=128 inference latencies."""
    model.eval()
    sample_b1 = torch.randn(1, 1, 28, 28)
    sample_b128 = torch.randn(128, 1, 28, 28)
    n_params = sum(p.numel() for p in model.parameters())
    macs, _ = thop_profile(model, inputs=(sample_b1,), verbose=False)

    return {
        "parameters": int(n_params),
        "thop_macs": int(macs),
        "thop_flops": int(macs * 2),
        "median_latency_b1_ms": _median_latency_ms(model, sample_b1, warmups=15, repeats=100),
        "median_latency_b128_ms": _median_latency_ms(model, sample_b128, warmups=5, repeats=20),
    }
