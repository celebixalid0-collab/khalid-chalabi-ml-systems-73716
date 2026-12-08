"""Forward vs backward pass latency profiler (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import time
import numpy as np

from src.network import KhalidDigitsMLP


def benchmark_forward_backward_timing(
    model: KhalidDigitsMLP,
    X_batch: np.ndarray,
    Y_batch: np.ndarray,
    num_runs: int = 100,
) -> dict:
    """Profile forward and backward pass latencies over `num_runs` repetitions."""
    for _ in range(10):
        model.forward(X_batch, Y_batch)
        model.backward()

    fwd_ms = []
    bwd_ms = []
    for _ in range(num_runs):
        t0 = time.perf_counter_ns()
        model.forward(X_batch, Y_batch)
        fwd_ms.append((time.perf_counter_ns() - t0) / 1e6)

        t1 = time.perf_counter_ns()
        model.backward()
        bwd_ms.append((time.perf_counter_ns() - t1) / 1e6)

    med_fwd = float(np.median(fwd_ms))
    med_bwd = float(np.median(bwd_ms))
    ratio = med_bwd / med_fwd if med_fwd > 0 else 0.0
    print(f"Median forward: {med_fwd:.4f} ms | Median backward: {med_bwd:.4f} ms | Ratio: {ratio:.2f}x")
    return {
        "median_forward_ms": med_fwd,
        "median_backward_ms": med_bwd,
        "ratio": ratio,
    }
