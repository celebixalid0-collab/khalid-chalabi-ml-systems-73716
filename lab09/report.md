# Lab 09 — CPU Inference, Roofline Probes & Energy Estimation

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Workload:** Distilled `KhalidStudentCNN` (FP32) from Lab 08 on Fashion-MNIST
- **Protocol:** `seed=42`, 10 warm-up iterations, 100 timed repetitions, 1 intra-op thread for single-image latency ([`benchmark_protocol.md`](benchmark_protocol.md))

---

## Hardware Context

- **Measured Host CPU:** `12th Gen Intel(R) Core(TM) i9-12900H` (14 physical / 20 logical cores, 6 P-cores + 8 E-cores, up to 5.00 GHz P-core turbo).
- **Analytical Upper Bounds (Reference Only):** Nominal P-core AVX2 FP32 bound `6 × 5 GHz × 32 FLOP/cycle = 960 GFLOP/s`; dual-channel DDR5-4800 theoretical ceiling `76.8 GB/s`. Actual sustained throughput sits lower due to thermal/power limits, all-core turbo throttling, and background OS applications.
- **Energy Tracking:** CodeCarbon offline tracker (`country_iso_code="POL"`), reporting software-estimated CPU + RAM energy rather than physical wall-meter power.

---

## Measured System Results

### 1. Single-Image Inference Latency (1 Thread, 100 Repeats)

| p50 | p95 | p99 | Mean | Std Dev |
| :---: | :---: | :---: | :---: | :---: |
| **1.294 ms** | **1.673 ms** | **1.986 ms** | 1.358 ms | 0.189 ms |

![Latency Histogram](results/latency_histogram.png)

### 2. Batch Throughput Scaling (20 Repeats per Batch Size)

| Batch Size | Median Latency (ms) | Throughput (img/s) |
| :---: | :---: | :---: |
| 1 | 1.448 | 691 |
| 2 | 2.217 | 902 |
| **4** | **1.422** | **2,813** |
| 8 | 6.925 | 1,155 |
| 16 | 8.668 | 1,846 |
| 32 | 15.821 | 2,023 |
| 64 | 30.404 | 2,105 |
| 128 | 66.309 | 1,930 |

![Batch Throughput](results/batch_throughput.png)

### 3. Intra-Op Thread Scaling (3 Trials × 100 Repeats)

| Threads | Mean p50 (ms) | Std Dev (ms) | Speedup vs. 1 Thread |
| :---: | :---: | :---: | :---: |
| 1 | 1.301 | 0.106 | 1.00× |
| 2 | 1.010 | 0.037 | 1.29× |
| **4** | **0.888** | 0.079 | **1.47×** |
| 8 | 1.666 | 0.300 | 0.78× |
| 20 | 1.903 | 0.092 | 0.68× |

### 4. Roofline Probes (`1 Thread` Matmul & Streaming Add)

- **Square GEMM (`matmul-128` to `matmul-2048`):** Achieved **`22.18–23.84 GFLOP/s`** (`22.18 GFLOP/s` at `N=2048`).
- **8M-Element Vector Add (`elementwise-add`):** Achieved **`9.53 GB/s`** streaming memory bandwidth.

### 5. PyTorch vs. ONNX Runtime & CodeCarbon Estimates

| Runtime | Trial p50s (ms) | Mean p50 (ms) | Gap vs. Pooled Variation |
| :--- | :---: | :---: | :---: |
| **PyTorch (CPU)** | `2.906, 2.846, 2.665` | 2.806 | `2.551 ms` gap > `0.130 ms` variation (**11.0× faster in ORT**) |
| **ONNX Runtime (`CPUExecutionProvider`)** | `0.270, 0.276, 0.219` | **0.255** | Significant speedup |

- **Training Workload (16,000 images, 1 epoch, 26.43 s):** `0.000231 kWh`, `0.000136 kg CO2e` (`results/training_emissions.csv`).
- **Inference Workload (10,000 images, 9.13 s):** `0.000097 kWh`, `0.0000572 kg CO2e` (`results/inference_emissions.csv`).

---

## Key Takeaways

1. **ONNX Runtime Eliminates Small-Model Dispatch Overhead:** On single-image inference (`KhalidStudentCNN`), ONNX Runtime cuts p50 latency from `2.806 ms` down to **`0.255 ms`** (`11.0×` speedup), well above run-to-run variance (`0.130 ms`).
2. **Thread Oversubscription Degrades Small-CNN Latency:** Scaling intra-op threads from 1 to 4 gives a modest `1.47×` gain (`0.888 ms`), after which synchronization overhead across E-cores/P-cores degrades performance (`1.903 ms` at 20 threads).
3. **Single-Thread Roofline Probes Highlight Memory-Bound Limits:** Streaming vector addition (`9.53 GB/s`) and single-thread GEMM (`22.2–23.8 GFLOP/s`) remain far below multi-core theoretical ceilings, underscoring why compact models and runtime graph optimization matter more than raw thread counts.
