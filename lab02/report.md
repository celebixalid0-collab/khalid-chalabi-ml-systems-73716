# Lab 02 — Pure-NumPy Neural Network & Gradient Verification

- **Student:** Khalid Chalabi
- **Student ID:** 73716
- **Course Reference:** Reddi, *Machine Learning Systems*, Chapter 3 (§§3.4–3.6)

---

## Scope & Implementation

Implemented a two-hidden-layer MLP (`KhalidDigitsMLP` in [`src/network.py`](src/network.py)) from scratch using only NumPy linear algebra (`src/layers.py`), trained on `sklearn.datasets.load_digits` (inputs scaled by $1/16$, 70/30 stratified split at `random_state=42`: 1,257 train / 540 test samples).

- **Architecture:** `64 -> W -> W -> 10` with ReLU hidden activations, Gaussian initialization $\mathcal{N}(0, 0.01^2)$, zero biases, and log-sum-exp stabilized softmax cross-entropy.
- **Sanity Checks:** Verified softmax probability rows sum to `1.0` within `1e-6`, and confirmed initial untrained loss (`2.302557`) matches $\ln(10) \approx 2.302585$.
- **Gradient Verification:** Checked 10 round-robin parameter coordinates across $W_1, W_2, W_3$ with centered finite differences ($\epsilon = 10^{-5}$).

---

## Empirical Results

### Numerical Gradient Audit (10 / 10 Passed)

| Check | Parameter | Analytical Gradient | Numerical Gradient | Relative Error | Result |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | `W1[37, 11]` | `+2.39568450e-05` | `+2.39568587e-05` | `5.74e-07` | PASS |
| 2 | `W2[12, 8]` | `+2.28132509e-05` | `+2.28132402e-05` | `4.72e-07` | PASS |
| 3 | `W3[15, 9]` | `+7.01319405e-06` | `+7.01319003e-06` | `5.74e-07` | PASS |
| 4 | `W1[11, 5]` | `-8.72545491e-05` | `-8.72545591e-05` | `1.15e-07` | PASS |
| 5 | `W2[15, 0]` | `-3.05108401e-05` | `-3.05108383e-05` | `6.02e-08` | PASS |
| 6 | `W3[0, 1]` | `-7.88078652e-05` | `-7.88078713e-05` | `7.77e-08` | PASS |
| 7 | `W1[12, 7]` | `-9.07251729e-05` | `-9.07251829e-05` | `1.10e-07` | PASS |
| 8 | `W2[13, 12]` | `+0.00000000e+00` | `+0.00000000e+00` | `0.00e+00` | PASS |
| 9 | `W3[6, 9]` | `+8.22058316e-05` | `+8.22058199e-05` | `1.42e-07` | PASS |
| 10 | `W1[50, 4]` | `-4.53115729e-05` | `-4.53115545e-05` | `4.06e-07` | PASS |

### Hyperparameter Grid (50 Epochs, Batch Size 32)

| Run Key | Width ($W$) | Learning Rate | Final Train Loss | Final Test Loss | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `W16_lr0.001` | 16 | 0.001 | 2.3026 | 2.3025 | 10.19% |
| `W16_lr0.01` | 16 | 0.010 | 2.3026 | 2.3025 | 10.19% |
| `W16_lr0.1` | 16 | 0.100 | 0.8444 | 0.9538 | 67.22% |
| `W64_lr0.001` | 64 | 0.001 | 2.3025 | 2.3025 | 10.19% |
| `W64_lr0.01` | 64 | 0.010 | 2.3024 | 2.3023 | 10.19% |
| **`W64_lr0.1`** | **64** | **0.100** | **0.1371** | **0.2067** | **94.44%** |

![Loss Curves](results/loss_curves.png)

### Forward vs. Backward Latency (100 Runs, $W=16$, Batch 32)

- **Median Forward Pass:** `0.0577 ms`
- **Median Backward Pass:** `0.0330 ms` (`0.57×` of forward on this small $64 \to 16 \to 16 \to 10$ batch due to NumPy softmax/loss overhead in the forward path and tiny BLAS dispatch sizes).
- **GEMM Operations Count:** Forward executes **3 GEMMs** ($X W_1, A_1 W_2, A_2 W_3$), whereas backward executes **5 GEMMs** ($A_2^T \delta_3, \delta_3 W_3^T, A_1^T \delta_2, \delta_2 W_2^T, X^T \delta_1$) to compute both parameter updates and downstream activation gradients.

---

## Key Takeaways

1. **Finite-Difference Checks Catch Subtle Indexing Bugs Early:** All 10 tested weights matched centered finite differences below $5.74 \times 10^{-7}$ relative error, confirming the analytical derivations in [`src/DERIVATIONS.md`](src/DERIVATIONS.md).
2. **Initialization Scale Governs Step-Size Sensitivity:** Small $\sigma = 0.01$ weights keep initial activations tiny, causing `lr <= 0.01` runs to stagnate near chance accuracy (10.19%) over 50 epochs while `lr = 0.1` with `W = 64` converges cleanly to **94.44%**.
3. **At Micro-Batch Sizes, Dispatch Overhead Masks FLOP Counts:** Even though backpropagation performs 5 GEMMs versus 3 in inference, at $N=32$ and $W=16$ Python function-call and `exp`/`log` overhead in the forward pass exceeds the tiny matrix-multiply cost difference.
