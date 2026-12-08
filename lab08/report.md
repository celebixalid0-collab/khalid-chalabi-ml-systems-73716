# Lab 08 — Quantization, ONNX Parity & Portable Model Selection

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Evaluation Set:** Fashion-MNIST test split (`10,000` images)
- **Calibration Set:** `500` seeded Fashion-MNIST training images (`seed=42`)
- **Quantized CPU Backend:** `onednn`

---

## Method Summary

Evaluated Lab 07 models (`KhalidTeacherCNN`, 50% globally pruned `KhalidTeacherCNN`, and distilled `KhalidStudentCNN`) under dynamic `qint8` quantization (`nn.Linear`), FX graph-mode static PTQ (`prepare_fx` / `convert_fx`), symmetric manual 8-, 4-, and 2-bit weight round-trip quantization (per-tensor vs. per-channel), and TorchScript-to-ONNX export (`opset=17`) verified via ONNX Runtime (`atol=1e-4`). Separately refreshed and bundled the Lab 04 Adult Census baseline in `results/adult_baseline_bundle.joblib`.

---

## Measured Results

### 1. Variant Accuracy, Latency & Footprint Comparison

| Variant | Accuracy | p50 Latency (ms) | State Size (bytes) | Backend |
| :--- | :---: | :---: | :---: | :---: |
| `baseline` (`KhalidTeacherCNN`) | 89.20% | 2.315 | 4,079,896 | `fp32` |
| `pruned` (50% global sparse) | **90.58%** | 2.518 | 4,079,896 | `fp32` |
| **`distilled` (`KhalidStudentCNN`)** | **88.46%** | **1.301** | **444,376** | **`fp32`** |
| `dynamic_quant` | 89.19% | 3.013 | 1,252,940 | `onednn` |
| `static_quant` | 89.22% | 2.550 | 1,035,517 | `onednn` |
| `pruned_plus_dynamic` | 90.57% | 3.197 | 1,252,940 | `onednn` |
| `distilled_plus_dynamic` | 88.42% | 1.800 | **161,804** | `onednn` |

![Accuracy vs Latency vs Size](results/accuracy_latency_size.png)

### 2. Symmetric Weight Round-Trip MSE (`features[0].weight`)

| Bit Width | Per-Tensor MSE | Per-Channel MSE | Improvement |
| :---: | :---: | :---: | :---: |
| **8-bit** | `8.25e-07` | `4.35e-07` | 1.90× lower MSE |
| **4-bit** | `2.69e-04` | `1.41e-04` | 1.90× lower MSE |
| **2-bit** | `1.58e-02` | `8.13e-03` | 1.94× lower MSE |

### 3. ONNX Export Parity & Lab 04 Milestone

- **Selected Deployment Artifact:** Distilled FP32 `KhalidStudentCNN` (`results/deployment_model.pt`, `88.46%` accuracy).
- **ONNX Validation:** Exported to `results/deployment_model.onnx` (`437,666` bytes); max absolute logit divergence against PyTorch was **`2.86e-06`**, well inside `1e-4`.
- **Adult Census Milestone:** Retrained and saved `results/adult_baseline_bundle.joblib` with `results/metrics.json` — accuracy **`85.85%`**, F1 **`0.6712`**, precision **`0.7555`**, recall **`0.6038`**.

---

## Key Takeaways

1. **Distilled FP32 Student Wins on Latency-Size Balance:** `distilled` achieved the lowest single-image CPU latency (`1.301 ms`) at `444 KB`, whereas adding dynamic `qint8` shrunk the state dict further (`161.8 KB`) at the cost of slower dequantization dispatch (`1.800 ms`).
2. **Dense Masking Leaves Checkpoint Footprint Unchanged:** Although the 50% pruned model reached `90.58%` accuracy, its dense state dict stayed at `4,079,896` bytes without sparse storage encoding.
3. **Per-Channel Scaling Cuts Quantization Error Nearly in Half:** Assigning per-output-channel scale factors lowered MSE by ~1.9× across 8-, 4-, and 2-bit round-trips, and ONNX export preserved PyTorch logits to `2.86e-06`.
