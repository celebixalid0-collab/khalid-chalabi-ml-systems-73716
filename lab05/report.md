# Lab 05 — Autograd Internals, Graph Compilation & Tensor Contiguity

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Course Reference:** Reddi, *Machine Learning Systems*, Chapter 7 (§§7.3–7.8)

---

## Overview

This module inspects the execution stack sitting between mathematical expressions and CPU kernels across three experiments:
1. **Scalar Reverse-Mode DAG (`src/engine.py`, `src/verification.py`):** Custom `ScalarNode` computational graph supporting `+`, `*`, `**`, `relu`, `sigmoid`, `log`, post-order topological sorting, and gradient accumulation (`+=`).
2. **Framework Overhead Benchmark (`src/train_moons.py`):** 5-trial median comparison training a `2 -> 8 -> 1` MLP on `make_moons(n=100, noise=0.1)` for 40 epochs (SGD `lr=0.25`) using our Python scalar engine vs. PyTorch.
3. **Graph Tracing & Stride Locality (`src/graph_compiler_bench.py`):** Compares eager vs. `torch.jit.trace` latency on `SystemsSmallNet` and measures row-reduction latency on contiguous vs. transposed $2048 \times 2048$ `float32` tensors.

---

## 1. Autograd Verification

Evaluated $\mathcal{L} = \sum_{i=1}^{4} \text{ReLU}((a_i b_i + c_i)^2)$ on $a=[1.5,-2.0,0.75,-0.5]$, $b=[-3.0,4.0,1.25,2.5]$, $c=[2.0,1.5,-3.5,0.2]$ against PyTorch `float64` autograd and central finite differences ($\epsilon = 10^{-7}$):

- **Forward Value:** Custom = `56.16890625`, PyTorch = `56.16890625` ($\Delta = 0.00$)
- **Max Absolute Diff vs. PyTorch:** `0.00e+00` (passes `< 1e-6`)
- **Max Absolute Diff vs. Finite Difference:** `4.53e-08`

| Parameter | Custom Engine | PyTorch Autograd | Central FD | Abs Diff vs. PyTorch |
| :--- | :---: | :---: | :---: | :---: |
| `a[0]..a[3]` | `15.0, -52.0, -6.40625, -5.25` | `15.0, -52.0, -6.40625, -5.25` | `15.000, -52.000, -6.406, -5.250` | `0.00e+00` |
| `b[0]..b[3]` | `-7.5, 26.0, -3.84375, 1.05` | `-7.5, 26.0, -3.84375, 1.05` | `-7.500, 26.000, -3.844, 1.050` | `0.00e+00` |
| `c[0]..c[3]` | `-5.0, -13.0, -5.125, -2.1` | `-5.0, -13.0, -5.125, -2.1` | `-5.000, -13.000, -5.125, -2.100` | `0.00e+00` |

---

## 2. `make_moons` Training: Scalar Python vs. Vectorized PyTorch

| Trial | Custom Engine (ms) | Custom Final Loss | PyTorch Engine (ms) | PyTorch Final Loss |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 3600.79 | 0.3288 | 43.45 | 0.3518 |
| 2 | 2489.54 | 0.3288 | 11.73 | 0.3518 |
| 3 | 2678.99 | 0.3288 | 12.44 | 0.3518 |
| 4 | 2810.29 | 0.3288 | 28.85 | 0.3518 |
| 5 | 2852.87 | 0.3288 | 13.63 | 0.3518 |
| **Median** | **2810.29 ms** (88.0% acc) | **0.3288** | **13.63 ms** (84.0% acc) | **0.3518** |

The pure-Python scalar DAG is **206.3× slower** than PyTorch because every scalar operation allocates heap `ScalarNode` objects, sets, and closures inside interpreted loops rather than executing batched C++/SIMD BLAS kernels over contiguous arrays.

---

## 3. Graph Tracing & Tensor Memory Contiguity

- **Eager vs. Traced (`SystemsSmallNet`, 1,000 iterations):**
  - Eager latency: `35.34 µs/iter`
  - TorchScript traced latency: `26.52 µs/iter` (**1.33× speedup** by removing Python module dispatch overhead)
  - `torch.compile`: Unavailable on this Windows host without MSVC `cl` (`InvalidCxxCompiler`).
- **2048 × 2048 `float32` Row-Sum Contiguity Probe (16 MB tensor):**
  - Contiguous (`stride=[2048, 1]`): **`0.167 ms`**
  - Transposed non-contiguous (`stride=[1, 2048]`): **`0.284 ms`** (**1.70× slowdown** due to strided cache-line misses across 8,192-byte jumps)
  - Explicit `.contiguous()` copy: **`6.223 ms`** (far costlier than a single strided reduction unless amortized over many subsequent ops)

---

## Artifacts

- [`src/engine.py`](src/engine.py) — Scalar DAG autograd core
- [`src/verification.py`](src/verification.py) & [`results/verification_metrics.json`](results/verification_metrics.json)
- [`src/train_moons.py`](src/train_moons.py) & [`results/moons_benchmark.json`](results/moons_benchmark.json)
- [`src/graph_compiler_bench.py`](src/graph_compiler_bench.py) & [`results/compiler_contiguity_benchmarks.json`](results/compiler_contiguity_benchmarks.json)
