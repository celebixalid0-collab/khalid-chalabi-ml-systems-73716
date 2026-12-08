# Machine Learning Systems Portfolio

**Author:** Khalid Chalabi · **Student ID:** 73716
**Track:** Systems & Software Engineering, Vistula University  
**Academic year:** 2025/2026

This repository contains ten practical studies in model implementation, training systems, deployment, and measurement. Each lab keeps its code, results, and report together under `labXX/`.

## Lab index

| Lab | Focus |
|---|---|
| 01 | Establishing latency, memory, and environment baselines for a compact classifier |
| 02 | Implementing a NumPy neural network and checking its gradients numerically |
| 03 | Comparing model cost, FLOPs, parameter counts, and measured performance |
| 04 | Building a validated tabular data pipeline with leakage controls |
| 05 | Implementing scalar autodiff and measuring compiler and memory-layout effects |
| 06 | Running repeatable training, profiling, worker, batch-size, and optimizer studies |
| 07 | Measuring pruning and knowledge distillation for model compression |
| 08 | Comparing quantization and export options for deployment |
| 09 | Benchmarking inference throughput, latency, thread scaling, and energy estimates |
| 10 | Serving predictions with FastAPI and measuring load and input drift |

## Environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open each lab's `report.md` for its procedure and findings. Reproduction commands and generated artifacts are documented alongside the corresponding source under that lab's `src/` and `results/` directories.
