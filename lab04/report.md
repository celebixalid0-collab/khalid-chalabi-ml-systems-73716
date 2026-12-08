# Lab 04 — Tabular Data Pipeline & Leakage-Free Engineering

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Course Reference:** Reddi, *Machine Learning Systems*, Chapters 5 and 6

---

## Pipeline Design

Built a modular data-engineering workflow ([`src/pipeline_runner.py`](src/pipeline_runner.py)) targeting the OpenML UCI Adult dataset (`version=2`, 48,842 rows $\times$ 15 columns) with strict zero-leakage guarantees and cryptographic SHA-256 lineage tracking:

1. **Lossless Ingestion (`src/ingestion.py`):** Fetches all 48,842 rows without pre-filtering or silent drops.
2. **Schema & Bounds Validation (`src/validation.py`):** Verifies column types and numeric ranges (`age` $\in [17, 90]$, `hours-per-week` $\in [1, 99]$; 0 range violations detected) and logs missingness (`workclass` 5.73%, `occupation` 5.75%, `native-country` 1.75%) to `reports/validation_report.md`.
3. **Train-Isolated Preprocessing (`src/transformation.py`):** Performs a 70/30 stratified split (`random_state=42`: 34,189 train / 14,653 test) *before* fitting any statistics. Drops 24 exact duplicate rows from the training split only (34,165 remaining), fits numeric medians, 1st/99th percentile clipping bounds, and categorical modes strictly on training data, and serializes the transformer to [`results/preprocessor.joblib`](results/preprocessor.joblib).
4. **Feature Synthesis & Evaluation (`src/feature_engineering.py`):** Evaluates `LogisticRegression(max_iter=1000)` before and after adding `capital_net` and `hours_per_age`.
5. **Label-Conflict Audit (`src/label_audit.py`):** Audits identical feature vectors carrying contradictory target labels (`reports/label_quality_report.md`).

---

## Measured Results

### Baseline Classifier With vs. Without Engineered Features

| Model Variant | Test Accuracy | F1 (`>50K`) | Precision | Recall | Delta vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline Features Only** | **0.8559** | **0.6658** | 0.7481 | 0.5998 | — |
| **With `capital_net` & `hours_per_age`** | **0.8585** | **0.6712** | 0.7555 | 0.6038 | **+0.0026 Acc / +0.0054 F1** |

### Data Integrity & Audit Telemetry

| Check | Observed Value | Pipeline Action |
| :--- | :--- | :--- |
| **Raw Dataset Shape** | 48,842 rows $\times$ 15 cols | Retained losslessly at ingestion |
| **Range Violations** | 0 out-of-bounds records | Verified against schema contract |
| **Train-Only Deduplication** | 24 exact duplicates removed | Test split (14,653 rows) left untouched |
| **Conflicting Feature Rows** | 111 duplicate feature rows; 5 conflicting groups (10 rows) | Documented in audit report without silent deletion |
| **Processed Train SHA-256** | `f675b23dff94...` | Recorded in `config/config.yaml` |
| **Processed Test SHA-256** | `78963484bb3e...` | Recorded in `config/config.yaml` |

---

## Key Takeaways

1. **Splitting Before Fitting Eliminates Leakage:** Computing medians, modes, clipping bounds, scalers, and one-hot dictionaries exclusively on the 70% training split ensures test metrics reflect true out-of-sample generalization.
2. **F1-Score Guards Against Majority-Class Illusion:** Because ~75.9% of records fall in `<=50K`, F1 (rising from `0.6658` to `0.6712`) captures precision-recall progress on the minority `>50K` class far better than raw accuracy alone.
3. **Duplicate Label Conflicts Establish an Irreducible Noise Floor:** Detecting 5 feature combinations (10 rows) with identical attributes yet opposite income labels highlights real-world census ambiguity and unobserved features.
