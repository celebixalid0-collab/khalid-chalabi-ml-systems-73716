# Analytical Backpropagation Derivations — Lab 02

- **Author:** Khalid Chalabi (Student ID: 73716)
- **Model:** Two-Hidden-Layer MLP (`64 -> W -> W -> 10`, ReLU + Softmax Cross-Entropy)

---

## 1. Forward Equations

Given mini-batch $X \in \mathbb{R}^{N \times 64}$ and one-hot targets $Y \in \{0,1\}^{N \times 10}$:

$$Z_1 = X W_1 + \mathbf{1}_N b_1^T, \qquad A_1 = \max(0, Z_1)$$
$$Z_2 = A_1 W_2 + \mathbf{1}_N b_2^T, \qquad A_2 = \max(0, Z_2)$$
$$Z_3 = A_2 W_3 + \mathbf{1}_N b_3^T, \qquad P_{ik} = \frac{e^{Z_{3,ik}}}{\sum_{j=1}^{10} e^{Z_{3,ij}}}$$
$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{10} Y_{ik} \ln(P_{ik})$$

---

## 2. Reverse-Mode Chain Rule Gradients

### Output Logits ($Z_3$)
Combining the cross-entropy derivative $\frac{\partial \mathcal{L}_i}{\partial P_{ij}} = -\frac{Y_{ij}}{P_{ij}}$ with the softmax Jacobian $\frac{\partial P_{ij}}{\partial Z_{3,ik}} = P_{ik}(\delta_{jk} - P_{ij})$ and using $\sum_{j=1}^{10} Y_{ij} = 1$ collapses the expression cleanly:

$$\delta_3 = \frac{\partial \mathcal{L}}{\partial Z_3} = \frac{1}{N}(P - Y) \in \mathbb{R}^{N \times 10}$$

### Output Affine Layer ($W_3, b_3$) & Layer 2 Hidden Gradients
$$\frac{\partial \mathcal{L}}{\partial W_3} = A_2^T \delta_3, \qquad \frac{\partial \mathcal{L}}{\partial b_3} = \mathbf{1}_N^T \delta_3, \qquad \frac{\partial \mathcal{L}}{\partial A_2} = \delta_3 W_3^T$$

$$\delta_2 = \frac{\partial \mathcal{L}}{\partial Z_2} = (\delta_3 W_3^T) \odot \mathbf{1}(Z_2 > 0)$$
$$\frac{\partial \mathcal{L}}{\partial W_2} = A_1^T \delta_2, \qquad \frac{\partial \mathcal{L}}{\partial b_2} = \mathbf{1}_N^T \delta_2, \qquad \frac{\partial \mathcal{L}}{\partial A_1} = \delta_2 W_2^T$$

### Input Affine Layer ($W_1, b_1$)
$$\delta_1 = \frac{\partial \mathcal{L}}{\partial Z_1} = (\delta_2 W_2^T) \odot \mathbf{1}(Z_1 > 0)$$
$$\frac{\partial \mathcal{L}}{\partial W_1} = X^T \delta_1, \qquad \frac{\partial \mathcal{L}}{\partial b_1} = \mathbf{1}_N^T \delta_1$$

---

## 3. Centered Finite-Difference Check

Each sampled scalar weight $\theta_j$ is perturbed by $\pm \epsilon$ ($\epsilon = 10^{-5}$) and compared against its analytical gradient:

$$g_{\text{num}}(\theta_j) = \frac{\mathcal{L}(\theta_j + \epsilon) - \mathcal{L}(\theta_j - \epsilon)}{2\epsilon}, \qquad \text{RelErr} = \frac{|g_{\text{analytic}} - g_{\text{num}}|}{\max(|g_{\text{analytic}}|, |g_{\text{num}}|, 10^{-12})}$$
