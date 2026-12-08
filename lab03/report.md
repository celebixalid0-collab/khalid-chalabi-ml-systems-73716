# Lab 03 — Neural Architectures & Compute-Accuracy Trade-offs

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Course Reference:** Reddi, *Machine Learning Systems*, Chapter 4 (§§4.2–4.3, §§4.5–4.7)

---

## Objective

Implement three distinct Fashion-MNIST classifiers—an MLP (`KhalidDensePerceptron`), a 2D CNN (`KhalidConvNet`), and a patch-based Vision Transformer (`KhalidTransformerClassifier`)—then compare hand-derived parameter and FLOP budgets against `thop` profiling, measure batch-1 and batch-128 inference latencies, and evaluate 5-epoch test accuracy.

---

## Architecture & Training Setup

- **Dataset:** Fashion-MNIST (`28×28` grayscale, 10 classes), normalized with `mean=0.2860, std=0.3530`. Training pool (60,000 images) split 55,000/5,000 (train/val) using `seed=42`; evaluated on the 10,000-image test split (`batch_size=128`, Adam `lr=1e-3`, 5 epochs).
- **Models (`src/models/`):**
  - **`KhalidDensePerceptron` (MLP):** `784 -> 256 -> 128 -> 10` with `Dropout(0.2)` (**235,146** parameters).
  - **`KhalidConvNet` (CNN):** `Conv2d(1,16,3,pad=1)->ReLU->MaxPool2d(2)` + `Conv2d(16,32,3,pad=1)->ReLU->MaxPool2d(2)` + `Linear(1568,10)` (**20,490** parameters).
  - **`KhalidTransformerClassifier` (ViT):** `16` patches (`7×7` -> `64` dim) + learnable positional embedding (`1,024` params) + 2 encoder layers (`nhead=4, dim_feedforward=128`) + mean pool + `Linear(64,10)` (**71,818** parameters).

---

## Measured Efficiency & Accuracy Matrix

| Family | Class Name | Params | Hand Layer FLOPs (Key Stage) | `thop` MACs (b=1) | Median b=1 Latency | Median b=128 Latency | 5-Epoch Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | `KhalidDensePerceptron` | **235,146** | 401,408 (`Linear 784->256`) | 234,752 | **0.184 ms** | **1.09 ms** | 87.53% |
| **CNN** | `KhalidConvNet` | **20,490** | 225,792 (`Conv1 1->16`) | 1,031,744 | **0.683 ms** | **17.85 ms** | **89.74%** |
| **Attention** | `KhalidTransformerClassifier` | **71,818** | 393,216 (`QKV Proj`) | 591,488 | **0.342 ms** | **2.43 ms** | 85.91% |

### Pareto Trade-Off Visualization

![Efficiency Trade-offs](results/tradeoff_plots.png)

### Analytical Parameter & FLOP Derivation Diagram

![FLOPs Derivation Diagram](results/flops_derivation_diagram.png)

### Why Hand FLOPs Differ from `thop` Telemetry

1. **MAC vs. FLOP Factor of 2:** `thop` reports Multiply-Accumulate counts (`MACs`), whereas hardware FLOPs count both multiply and add (`1 MAC = 2 FLOPs`), so `thop_flops = 2 × thop_macs`.
2. **Non-Linear & Pooling Exclusions:** `thop` omits `ReLU` and `MaxPool2d` memory/comparison operations as negligible relative to GEMM and convolution kernels; additionally, parameterless positional tensors/buffer indexing are tracked differently from trainable `nn.Parameter` counts (`71,818` total params includes the `1,024` positional embedding weights).

---

## Key Takeaways

1. **Spatial Weight Sharing Beats Raw Parameter Count:** `KhalidConvNet` reaches the highest accuracy (**89.74%**) with **11.5× fewer parameters** than `KhalidDensePerceptron` (`20,490` vs. `235,146`), demonstrating that 2D inductive bias outperforms dense memorization on image grids.
2. **Parameter Count Does Not Predict Compute or Latency:** Despite having the fewest parameters (`20,490`), the CNN performs **4.4× more MACs** (`1.03M`) than the MLP (`234.8k`) because `3×3` filters sweep across every spatial pixel, yielding the slowest batch-128 pass (`17.85 ms` vs. `1.09 ms`).
3. **Dense Matrix Operations Saturate CPU Vector Units Better Than Small Spatial Loops:** Both `KhalidDensePerceptron` (`1.09 ms` at `b=128`) and the compact 16-token `KhalidTransformerClassifier` (`2.43 ms` at `b=128`) scale cleanly with batching via dense BLAS matrix multiplications.
