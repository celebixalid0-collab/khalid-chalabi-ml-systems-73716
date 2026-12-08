# Dataset Card — UCI Adult Census Income

- **Maintainer:** Khalid Chalabi (Student ID: 73716)
- **OpenML Identifier:** `adult` (Version 2)
- **Prediction Task:** Binary income classification (`>50K` vs. `<=50K`)

---

## 1. Provenance & Composition

- **Origin:** 1994 U.S. Census Bureau extract curated by Kohavi & Becker.
- **Volume:** 48,842 records $\times$ 15 attributes (6 numeric, 8 categorical, 1 binary target `income`).
- **Stratified Split (`random_state=42`):**
  - Training split (70%): 34,189 raw rows $\to$ **34,165 rows** after removing 24 exact intra-split duplicates.
  - Test split (30%): **14,653 rows** preserved completely untouched.
- **Engineered Features:** `capital_net` (`capital-gain - capital-loss`) and `hours_per_age` (`hours-per-week / (age - 16)`).

---

## 2. Schema, Missingness & Known Biases

- **Missing Values:** Recorded in three categorical fields — `workclass` (2,799 / 5.73%), `occupation` (2,809 / 5.75%), and `native-country` (857 / 1.75%) — imputed strictly using training-partition modes.
- **Class Imbalance:** ~75.9% `<=50K` versus ~24.1% `>50K`, making F1-score essential alongside accuracy.
- **Demographic & Distributional Skew:** Historical 1994 census sample skews heavily toward U.S. respondents (~89.7%) and male high-income representation; capital gains are zero for >91% of individuals and capped at 99,999.
- **Privacy & Fairness:** Direct PII is absent and `fnlwgt` is a census sampling weight, but protected attributes (`sex`, `race`) remain present and require fairness auditing before any real-world deployment.

---

## 3. Reproducibility Artifacts

- **Fitted Preprocessor:** [`results/preprocessor.joblib`](preprocessor.joblib)
- **Configuration & SHA-256 Digests:** [`../config/config.yaml`](../config/config.yaml)
- **Execution Command:** `python src/pipeline_runner.py`
