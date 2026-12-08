"""Baseline systems benchmarking on Breast Cancer Wisconsin (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 42
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _median_train_ms(builder, X_train: np.ndarray, y_train: np.ndarray, repeats: int = 5) -> tuple[object, float]:
    """Run one warmup fit followed by `repeats` timed fits; return last model and median ms."""
    builder().fit(X_train, y_train)
    timings = []
    fitted = None
    for _ in range(repeats):
        estimator = builder()
        t0 = time.perf_counter_ns()
        estimator.fit(X_train, y_train)
        timings.append((time.perf_counter_ns() - t0) / 1e6)
        fitted = estimator
    return fitted, float(np.median(timings))


def _median_infer_ms(estimator, single_row: np.ndarray, repeats: int = 100) -> float:
    """Measure median single-sample prediction latency in milliseconds."""
    for _ in range(10):
        estimator.predict(single_row)
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        estimator.predict(single_row)
        timings.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.median(timings))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    probe = X_test[:1]
    proc = psutil.Process(os.getpid())

    specs = [
        (
            "LogisticRegression",
            lambda: LogisticRegression(max_iter=1000, random_state=SEED),
            RESULTS_DIR / "lr_model.joblib",
        ),
        (
            "RandomForestClassifier",
            lambda: RandomForestClassifier(n_estimators=100, random_state=SEED),
            RESULTS_DIR / "model.joblib",
        ),
    ]

    records = []
    for label, factory, artifact_path in specs:
        model, train_ms = _median_train_ms(factory, X_train, y_train)
        infer_ms = _median_infer_ms(model, probe)
        test_acc = float(model.score(X_test, y_test))
        joblib.dump(model, artifact_path)
        size_bytes = artifact_path.stat().st_size
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        records.append(
            {
                "model": label,
                "test_accuracy": round(test_acc, 4),
                "train_median_ms": round(train_ms, 4),
                "infer_median_ms": round(infer_ms, 4),
                "size_bytes": int(size_bytes),
                "size_kb": round(size_bytes / 1024.0, 2),
                "rss_mb": round(rss_mb, 2),
            }
        )

    csv_rows = [{"model": r["model"], "test_accuracy": f"{r['test_accuracy']:.4f}"} for r in records]
    pd.DataFrame(csv_rows).to_csv(RESULTS_DIR / "baseline_accuracy.csv", index=False)

    summary = {
        "student": "Khalid Chalabi (73716)",
        "dataset": "sklearn.datasets.load_breast_cancer",
        "split": {"train": int(len(X_train)), "test": int(len(X_test)), "seed": SEED},
        "models": records,
    }
    (RESULTS_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
