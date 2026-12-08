# Lab 06 — Reproducible Training Pipeline & Performance Profiling

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Model:** `KhalidConvNet` (from Lab 03)
- **Dataset:** Fashion-MNIST (`16,000` training subset / `10,000` test set, `seed=42`)

---

## Experimental Setup

Using [`config.yaml`](config.yaml) and [`src/run_studies.py`](src/run_studies.py), all training runs were executed deterministically on CPU with metrics persisted to CSV/JSON and tracked locally in MLflow (`Khalid Chalabi Lab 06 Training (73716)`):
- **Single-epoch phase breakdown:** Wall-clock timers wrapped around data loading, forward pass, backward pass, and optimizer update alongside `torch.profiler` CPU tracing.
- **Worker scaling:** One full pass over the 16,000-image subset across `num_workers` $\in \{0, 1, 2, 4, 8\}$.
- **Batch-size sweep:** 5 epochs of Adam (`lr=1e-3`) across batch sizes $\{32, 64, 128, 256, 512\}$ with background RSS polling (`psutil`).
- **Optimizer × scheduler grid:** 10 epochs across `{SGD, Adam}` $\times$ `{StepLR, CosineAnnealingLR, ReduceLROnPlateau}`.
- **Equivalence & recovery checks:** 4-step micro-batch gradient accumulation ($4 \times 64 \equiv 256$) and epoch-3 checkpoint save/restore.

---

## Measured Results

### 1. Single-Epoch Time Breakdown (11.79 s Total)

| Execution Phase | Share of Epoch |
| :--- | :---: |
| Data Loading (`DataLoader`) | **56.6%** |
| Forward Pass | **19.3%** |
| Backward Pass | **21.1%** |
| Optimizer Step | **3.0%** |

### 2. Windows `DataLoader` Worker Sweep

| `num_workers` | Elapsed (s) | Throughput (img/s) |
| :---: | :---: | :---: |
| **0** | **7.64** | **2,094** |
| 1 | 25.92 | 617 |
| 2 | 24.71 | 647 |
| 4 | 22.04 | 726 |
| 8 | 30.15 | 531 |

### 3. Five-Epoch Batch-Size Sweep

| Batch Size | Throughput (img/s) | Test Accuracy | Peak Process RSS (MB) |
| :---: | :---: | :---: | :---: |
| **32** | 812 | **87.29%** | 251.3 |
| 64 | 893 | 87.08% | 255.0 |
| 128 | 899 | 85.56% | 204.4 |
| 256 | 923 | 84.23% | **165.2** |
| **512** | **1,260** | 82.68% | 183.2 |

### 4. Ten-Epoch Optimizer × Scheduler Grid

| Optimizer | Scheduler | Test Accuracy | Validation Loss |
| :--- | :--- | :---: | :---: |
| SGD | StepLR | 85.95% | 0.4019 |
| SGD | CosineAnnealingLR | 86.11% | 0.4003 |
| SGD | ReduceLROnPlateau | 86.22% | 0.3891 |
| Adam | StepLR | 86.64% | 0.3830 |
| Adam | CosineAnnealingLR | 86.41% | 0.3892 |
| **Adam** | **ReduceLROnPlateau** | **86.73%** | **0.3698** |

### 5. Gradient Accumulation & Checkpoint Resume

- **Gradient Accumulation (`4 × 64` vs. `256`):** Maximum parameter deviation after matched SGD update was **`7.45e-09`** (floating-point precision match).
- **Checkpoint Resume:** Saving model and optimizer state at epoch 3 (`results/resume_checkpoint.pt`) and resuming through epoch 5 reached **`85.57%`** test accuracy, matching continuous 5-epoch training (`85.56%`).

---

## Key Takeaways

1. **Multiprocessing Workers Hurt Lightweight Windows In-Memory Datasets:** Although data loading takes 56.6% of the epoch, spawning Windows worker processes (`num_workers >= 1`) cuts throughput by **2.9×–3.9×** compared to single-process loading (`2,094` vs. `531–726` img/s).
2. **Throughput vs. Generalization Trade-Off Across Batch Sizes:** Batch 512 delivered peak throughput (`1,260` img/s) but dropped 5-epoch accuracy by `4.61` percentage points compared to batch 32 (`82.68%` vs. `87.29%`) due to fewer optimizer steps per epoch.
3. **Adaptive Scheduling & Exact State Checkpointing:** `Adam` paired with `ReduceLROnPlateau` achieved the lowest validation loss (`0.3698`) and highest accuracy (`86.73%`), while saving both model and optimizer state guaranteed seamless checkpoint recovery.
