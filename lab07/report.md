# Lab 07 — Model Compression: Pruning & Knowledge Distillation

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Course Reference:** Reddi, *Machine Learning Systems*, Chapters 9 & 10

---

## Scope & Architecture Comparison

Evaluated two orthogonal compression strategies on Fashion-MNIST (`16,000` training / `10,000` test images, `seed=42`):
1. **Magnitude & Structured Pruning (`src/pruning_engine.py`):** Applied global unstructured pruning, layer-wise unstructured pruning across $\{0\%, 25\%, 50\%, 75\%, 90\%, 95\%\}$, and $L_2$-norm structured filter pruning across $\{10\%, 25\%, 50\%\}$ on `KhalidTeacherCNN` (**1,017,602** parameters), followed by 3 epochs of mask-preserving Adam fine-tuning (`lr=2e-4`).
2. **Knowledge Distillation (`src/distillation_engine.py`):** Distilled soft logits ($T=4.0, \alpha=0.5$, 5 epochs) from `KhalidTeacherCNN` into `KhalidStudentCNN` (**108,958** parameters — a **9.34× parameter reduction**) and compared against training the identical student architecture from scratch with standard cross-entropy.

---

## 1. Teacher Baseline (`KhalidTeacherCNN`)

- **Parameters:** `1,017,602`
- **5-Epoch Test Accuracy:** **`89.20%`** (train time `130.53 s`)
- **Batch-64 CPU Latency:** **`19.84 ms`** (`0.314 ms/sample`)
- **On-Disk Footprint:** `3,985.3 KB` dense (`4,080,937` bytes) / `3,690.6 KB` gzip (`3,779,200` bytes)

---

## 2. Pruning Trade-Offs (Zero-Shot vs. Fine-Tuned)

### Global vs. Layer-Wise Unstructured Pruning

| Target Sparsity | Global Pre-FT Acc | Global Post-FT Acc | Global Batch-64 Latency | Global Gzip Size (KB) | Layer-Wise Pre-FT Acc | Layer-Wise Post-FT Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** | 89.20% | 89.20% | 20.15 ms | 3,690.6 | 89.20% | 89.20% |
| **25%** | 89.23% | **90.73%** | 18.92 ms | 3,028.7 | 86.35% | 90.56% |
| **50%** | 88.98% | 90.58% | 21.11 ms | 2,203.2 | 79.26% | 90.32% |
| **75%** | 88.87% | 90.66% | 22.27 ms | 1,291.1 | 34.28% | 89.12% |
| **90%** | 83.70% | 90.27% | 19.36 ms | 683.3 | 7.18% | 82.98% |
| **95%** | **60.66%** | **89.69%** | **18.51 ms** | **463.5** | 10.00% | 78.42% |

### Structured $L_2$ Filter Pruning

| Filter Sparsity | Pre-FT Acc | Post-FT Acc | Batch-64 Latency |
| :---: | :---: | :---: | :---: |
| **10%** | 84.04% | 90.34% | 18.31 ms |
| **25%** | 50.14% | 90.03% | 19.69 ms |
| **50%** | 26.64% | 89.13% | 17.61 ms |

![Sparsity Curves](results/sparsity_curves.png)

---

## 3. Knowledge Distillation vs. Plain Student (`KhalidStudentCNN`)

| Model Variant | Parameters | Test Accuracy | Batch-64 Median Latency | Dense Size (KB) |
| :--- | :---: | :---: | :---: | :---: |
| `KhalidTeacherCNN` (Teacher) | 1,017,602 | 89.20% | 19.84 ms | 3,985.3 |
| `KhalidStudentCNN` (Plain CE) | 108,958 | 87.35% | **8.81 ms** | **435.1** |
| `KhalidStudentCNN` (Distilled, $T=4, \alpha=0.5$) | 108,958 | **88.46%** (**+1.11%** vs. plain) | **9.38 ms** (**2.12×** faster vs. teacher) | **435.1** |

---

## Key Takeaways

1. **Global Pruning Beats Uniform Layer-Wise Pruning at High Sparsity:** At 95% sparsity, global ranking preserves critical early-layer filters and recovers from `60.66%` zero-shot to **`89.69%`** after fine-tuning, whereas uniform per-layer pruning collapses to `78.42%`.
2. **Dense CPU Kernels Do Not Accelerate Masked Zeroes:** Even with 95% of weights zeroed, dense PyTorch convolutions still execute full tensor shapes (`18.51 ms` vs. `19.84 ms` dense), whereas gzip compresses zero-runs by **8.60×** (`463.5 KB` vs. `3,985.0 KB` dense).
3. **Distillation Delivers Real Structural Speedups:** Shrinking the architecture directly to `KhalidStudentCNN` (`108,958` parameters) cuts dense storage by **9.16×** (`435.1 KB`), halves batch-64 CPU latency (**2.12× speedup**), and recovers **+1.11%** accuracy (`88.46%`) over plain training via teacher soft targets.
