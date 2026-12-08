"""Lossless OpenML Adult Census dataset ingestion (Khalid Chalabi, ID: 73716)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

LOG = logging.getLogger(__name__)
DATA_HOME = Path(__file__).resolve().parents[2] / "data" / "scikit_learn_data"


def load_raw_dataset() -> pd.DataFrame:
    """Fetch raw UCI Adult dataset (OpenML v2) without dropping any rows."""
    LOG.info("Fetching UCI Adult dataset (OpenML version=2)...")
    DATA_HOME.mkdir(parents=True, exist_ok=True)
    dataset = fetch_openml(name="adult", version=2, as_frame=True, parser="auto", data_home=str(DATA_HOME))
    raw_df = dataset.frame.copy()

    if "class" in raw_df.columns:
        raw_df = raw_df.rename(columns={"class": "income"})

    rows, cols = raw_df.shape
    LOG.info("Ingested Adult dataset: %d rows x %d columns.", rows, cols)
    if (rows, cols) != (48842, 15):
        LOG.warning("Expected shape (48842, 15), observed (%d, %d).", rows, cols)
    return raw_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    frame = load_raw_dataset()
    print(frame.head(3))
