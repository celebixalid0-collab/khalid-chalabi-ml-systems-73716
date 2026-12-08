# Lab 01 — Environment Setup & Baseline System Profiling

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Course Reference:** Reddi, *Machine Learning Systems*, Chapters 1, 2, and 12

---

## Objective

Establish a pinned, reproducible Python 3.11 ML systems environment and benchmark two classical tabular classifiers (`LogisticRegression` and `RandomForestClassifier`) on the Breast Cancer Wisconsin diagnostic dataset across accuracy, fit latency, single-sample inference time, serialized disk footprint, and process RSS memory.

---

## Experimental Protocol

1. **Environment Verification:** Logged runtime and package versions (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `torch`, `torchvision`, `torchinfo`, `thop`, `psutil`, `joblib`) to [`results/versions.txt`](results/versions.txt).
2. **Dataset & Split:** Loaded `load_breast_cancer(return_X_y=True)` (569 samples, 30 continuous features) and created a 70/30 stratified partition (`random_state=42`: 398 training, 171 test samples).
3. **Timing & Memory Discipline:**
   - **Training latency:** 1 warm-up fit followed by 5 timed fits; recorded median wall-clock duration.
   - **Single-sample inference latency:** 10 warm-up calls followed by 100 timed single-vector `predict()` calls; recorded median duration.
   - **Artifact size & RSS:** Serialized fitted estimators via `joblib.dump` (`lr_model.joblib`, `model.joblib`) and captured process RSS via `psutil.Process().memory_info().rss`.

---

## Measured System Telemetry

| Dimension | `LogisticRegression` | `RandomForestClassifier` (100 trees) | Notes |
| :--- | :---: | :---: | :--- |
| **Test Accuracy** | **0.9415** (94.15%) | **0.9357** (93.57%) | 171-sample stratified test split |
| **Median Fit Time** | **124.07 ms** | **161.90 ms** | Median of 5 fits after 1 warm-up |
| **Single-Sample Latency** | **0.1779 ms** | **4.9263 ms** | Median of 100 single-row predictions |
| **Serialized Size** | **1,103 bytes** (1.08 KB) | **290,889 bytes** (284.07 KB) | `joblib` on-disk artifact |
| **Process RSS** | **163.12 MB** | **164.77 MB** | Python process resident memory |

### Deployment Tier Assessment

| Target Tier | Memory Budget | Latency Target | Storage Ceiling | `LogisticRegression` | `RandomForestClassifier` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cloud** | $\ge 1\text{ GB}$ | $\le 100\text{ ms}$ | $\le 500\text{ MB}$ | Pass | Pass |
| **Edge Gateway** | $256\text{–}1024\text{ MB}$ | $\le 50\text{ ms}$ | $\le 50\text{ MB}$ | Pass | Pass |
| **Mobile / Embedded** | $64\text{–}256\text{ MB}$ | $\le 20\text{ ms}$ | $\le 10\text{ MB}$ | Pass | Pass |
| **TinyML (MCU)** | $\le 256\text{ KB}$ | $\le 10\text{ ms}$ | $\le 100\text{ KB}$ | **Pass** (1.08 KB) | **Fail** (284.07 KB) |

---

## Key Takeaways

1. **Compact Linear Models Dominate Tight Edge Budgets:** On this 30-feature tabular task, `LogisticRegression` outperforms the 100-tree random forest in test accuracy (94.15% vs. 93.57%) while using **264× less storage** (1.08 KB vs. 284.07 KB) and running **27.7× faster** per sample (0.178 ms vs. 4.926 ms).
2. **Tree Ensembles Trade Storage & Branching Latency for Nonlinearity:** Serializing 100 decision trees inflates binary footprint past typical microcontroller flash limits (100 KB) and introduces tree-traversal latency overhead without improving generalization here.
3. **Warm-Ups & Medians Stabilize Micro-Benchmarks:** Discarding cold-start overhead and taking medians over repeated runs filters out OS scheduling jitter, producing repeatable baselines in [`results/benchmark_summary.json`](results/benchmark_summary.json).
