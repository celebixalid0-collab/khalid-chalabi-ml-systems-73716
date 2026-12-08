"""Finite-difference gradient validation suite (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import numpy as np

from src.network import KhalidDigitsMLP


def perform_numerical_gradient_check(
    model: KhalidDigitsMLP,
    X_batch: np.ndarray,
    Y_batch: np.ndarray,
    eps: float = 1e-5,
    num_checks: int = 10,
    seed: int = 1,
) -> dict:
    """Compare analytical matrix-calculus gradients against two-sided finite differences."""
    model.forward(X_batch, Y_batch)
    model.backward()

    param_groups = [
        ("Layer 1 (W1)", model.fc1.W, model.fc1.dW),
        ("Layer 2 (W2)", model.fc2.W, model.fc2.dW),
        ("Layer 3 (W3)", model.fc3.W, model.fc3.dW),
    ]

    rng = np.random.RandomState(seed)
    checks = []
    passing_count = 0

    for idx in range(num_checks):
        layer_name, weights, grads = param_groups[idx % len(param_groups)]
        r = int(rng.randint(0, weights.shape[0]))
        c = int(rng.randint(0, weights.shape[1]))

        analytic = float(grads[r, c])
        original = float(weights[r, c])

        weights[r, c] = original + eps
        _, _, loss_plus = model.forward(X_batch, Y_batch)
        weights[r, c] = original - eps
        _, _, loss_minus = model.forward(X_batch, Y_batch)
        weights[r, c] = original

        numeric = float((loss_plus - loss_minus) / (2.0 * eps))
        denom = max(abs(analytic), abs(numeric), 1e-12)
        rel_error = abs(analytic - numeric) / denom
        passed = rel_error < 1e-6
        if passed:
            passing_count += 1

        checks.append(
            {
                "check": idx + 1,
                "layer": layer_name,
                "index": f"[{r}, {c}]",
                "analytic": analytic,
                "numeric": numeric,
                "rel_error": float(rel_error),
                "passed": bool(passed),
            }
        )
        tag = "PASS" if passed else "FAIL"
        print(
            f"Check {idx + 1:2d} | {layer_name:12s} [{r:2d},{c:2d}] | "
            f"Analytic={analytic:+.8e} | Numeric={numeric:+.8e} | RelErr={rel_error:.2e} [{tag}]"
        )

    assert passing_count >= 9, f"Expected >= 9/10 passing checks, got {passing_count}/{num_checks}"
    return {"passing_count": passing_count, "total_checks": num_checks, "details": checks}
