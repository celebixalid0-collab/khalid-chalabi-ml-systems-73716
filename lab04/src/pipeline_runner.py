"""End-to-end leakage-free tabular data pipeline (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from src.feature_engineering import evaluate_baseline_models
from src.ingestion import load_raw_dataset
from src.label_audit import perform_label_quality_audit
from src.transformation import CATEGORICAL_COLS, NUMERICAL_COLS, prepare_and_transform_data
from src.validation import generate_validation_markdown_report, validate_dataset

LOG = logging.getLogger(__name__)


def compute_dataset_sha256(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 digest of a DataFrame's CSV byte stream."""
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def execute_pipeline(config_path: Path | None = None) -> dict:
    """Orchestrate ingestion, validation, leakage-free split/transform, features, audit, and hashing."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    LOG.info("Starting Lab 04 Data Quality Pipeline — Khalid Chalabi (73716)")

    results_dir = LAB_DIR / "results"
    reports_dir = LAB_DIR / "reports"
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = config_path or (LAB_DIR / "config" / "config.yaml")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    config: dict = {
        "student": "Khalid Chalabi (73716)",
        "dataset_name": "adult",
        "openml_version": 2,
        "random_seed": 42,
        "train_split_ratio": 0.70,
        "test_split_ratio": 0.30,
        "target_column": "income",
        "features": {
            "numerical": NUMERICAL_COLS,
            "categorical": CATEGORICAL_COLS,
        },
        "engineered_features": ["capital_net", "hours_per_age"],
        "pipeline_version": "2.0.0",
    }

    raw_df = load_raw_dataset()
    validation_summary = validate_dataset(raw_df)
    generate_validation_markdown_report(validation_summary, str(reports_dir / "validation_report.md"))

    X_train_clean, X_test_clean, y_train, y_test, _ = prepare_and_transform_data(
        raw_df, random_state=config["random_seed"], output_dir=str(results_dir)
    )

    eval_metrics = evaluate_baseline_models(
        X_train_clean,
        X_test_clean,
        y_train,
        y_test,
        num_cols=NUMERICAL_COLS,
        cat_cols=CATEGORICAL_COLS,
        random_state=config["random_seed"],
        output_dir=str(results_dir),
    )

    audit_summary = perform_label_quality_audit(
        raw_df,
        random_state=config["random_seed"],
        output_path=str(reports_dir / "label_quality_report.md"),
    )

    train_hash = compute_dataset_sha256(pd.concat([X_train_clean, y_train], axis=1))
    test_hash = compute_dataset_sha256(pd.concat([X_test_clean, y_test], axis=1))

    config["data_hashes"] = {
        "processed_train_sha256": train_hash,
        "processed_test_sha256": test_hash,
    }
    config["validation_summary"] = {
        "total_rows": validation_summary["total_rows"],
        "total_columns": validation_summary["total_columns"],
        "range_violations_count": validation_summary["range_violations_count"],
        "missing_summary": validation_summary["missing_summary"],
    }
    config["audit_summary"] = audit_summary
    config["metrics"] = eval_metrics

    with cfg_path.open("w", encoding="utf-8") as handle:
        yaml.dump(config, handle, default_flow_style=False, sort_keys=False)

    LOG.info("Pipeline completed. Train SHA-256=%s", train_hash[:12])
    return config


if __name__ == "__main__":
    execute_pipeline()
