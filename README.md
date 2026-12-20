# Mode Connectivity and Model Merging under Different Optimisation Algorithms

**Seán White** — M.Sc. Special Topic (*Theories of Deep Learning*, C6.5; Lecturer: Prof. Jared Tanner), Mathematical Institute, University of Oxford · PhD in Machine Learning, Imperial College London

An empirical and theoretical study of how **optimisation dynamics** (SGD, full-batch GD, L-BFGS, K-FAC), **parameter symmetries** (permutation vs. scale), and **training-data overlap** govern loss-landscape geometry and zero-shot **weight-space model merging** in over-parameterised ReLU MLPs on MNIST.

---

## Key Findings

- **Implicit bias & basin geometry.** Small-batch SGD satisfies tighter linear-stability constraints on curvature non-uniformity $s = \lambda_{\max}(\Sigma^{1/2}) \le \sqrt{\mathcal{B}} / \eta$, biasing solutions toward flatter, lower-variability basins than full-batch GD and L-BFGS.
- **Permutation dominates scale symmetry.** For independently trained SGD ReLU MLPs, per-neuron $\ell_2$-norm correlation rises sharply from $\rho \approx 0.02$ to $\rho \approx 0.71$ after exact Hungarian weight matching — confirming that SGD selects consistent neuron scales and that permutation symmetry is the primary driver of naive interpolation barriers.
- **Optimiser-dependent mergeability.** Across SGD, GD, L-BFGS, and K-FAC, permutation matching consistently lowers interpolation barriers. For SGD, permutation-aware weight merging matches prediction-space ensembling; K-FAC attains lower absolute barriers both before (**~0.185** vs. **~0.273**) and after alignment (**~0.007** vs. **~0.012**), while SGD exhibits a larger relative reduction from permutation matching.
- **Data-overlap threshold for disjoint merging.** Models trained on completely disjoint digit classes (`0–4` vs. `5–9`) fail to merge cleanly even after permutation matching, but as little as **~10% shared training data ("leakage")** unlocks a sharp drop in merged loss toward the full-data baseline.

---

## Theoretical Background

### 1. Linear Stability of SGD Minima

For an over-parameterised empirical loss $\mathcal{L}(\theta) = \frac{1}{n}\sum_{j=1}^n \ell_j(\theta)$ with Hessian $H = \nabla^2 \mathcal{L}(x^\ast)$ and per-sample Hessians $H_i = \nabla^2 \ell_i(x^\ast)$, a global minimum $x^\ast$ is linearly stable under SGD (learning rate $\eta$, batch size $\mathcal{B}$) when

$$
\lambda_{\max}\!\left((I - \eta H)^2 + \frac{\eta^2 (n - \mathcal{B})}{\mathcal{B}(n - 1)} \Sigma\right) \le 1, \qquad \Sigma = \frac{1}{n}\sum_{i=1}^n H_i^2 - H^2.
$$

Writing sharpness $a = \lambda_{\max}(H)$ and non-uniformity $s = \lambda_{\max}(\Sigma^{1/2})$, the interpretable sufficient bounds satisfy

$$
0 \le a \le \frac{2}{\eta}, \qquad 0 \le s \le \frac{1}{\eta}\sqrt{\frac{\mathcal{B}(n-1)}{n - \mathcal{B}}} \;\approx\; \frac{\sqrt{\mathcal{B}}}{\eta} \quad (\mathcal{B} \ll n).
$$

For full-batch GD ($\mathcal{B} = n$), the non-uniformity constraint vanishes, leaving only $a \le 2/\eta$.

### 2. Permutation Invariance & Exact Weight Matching

In a bias-free ReLU MLP, permuting hidden units by any orthogonal permutation matrix $P \in \mathcal{S}_h$ ($P^\top P = I$) via $W_1 \mapsto P W_1$ and $W_2 \mapsto W_2 P^\top$ leaves the network function unchanged. Given two independently trained models $\Theta^A, \Theta^B$, the **linear interpolation loss barrier** along $\Theta^{AB}(\lambda) = (1 - \lambda)\Theta^A + \lambda\Theta^B$ is

$$
\mathcal{L}_B(\Theta^{AB}) = \max_{\lambda \in [0,1]} \mathcal{L}\!\bigl((1 - \lambda)\Theta^A + \lambda\Theta^B\bigr) - \frac{1}{2}\bigl(\mathcal{L}(\Theta^A) + \mathcal{L}(\Theta^B)\bigr).
$$

**Weight matching** aligns model $B$ to model $A$ purely in parameter space (no data required) by solving the linear assignment problem (Hungarian algorithm):

$$
P^\star = \arg\max_{P \in \mathcal{S}_h} \bigl\langle P,\; W_1^A (W_1^B)^\top \bigr\rangle_F.
$$

---

## Visual Results

### Permutation-Aware Model Merging

![Permutation-aware weight-space merging diagram](assets/permutation_merging_diagram.png)

> Hidden units of model $B$ are aligned to model $A$ via exact permutation matching before linear interpolation in weight space.

### Implicit Bias: Non-Uniformity & Sharpness vs. Batch Size

![Non-uniformity and sharpness across batch sizes and learning rates](assets/sharpness_and_nonuniformity.png)

> On 1,000 MNIST samples (so batch size $10^3$ corresponds to full-batch GD), increasing batch size raises both non-uniformity and sharpness across learning rates — directly reflecting the SGD linear-stability bound.

### Curved Mode Connectivity (Quadratic Bézier Path)

![Linear interpolation vs optimised quadratic Bézier curve](assets/bezier_mode_connectivity.png)

> 2-D loss-landscape slice between two independently trained minima (A and B). Direct linear interpolation (dashed) crosses a high-loss barrier, while an optimised quadratic Bézier curve (solid white) connects the same minima through a low-loss valley.

### Scale vs. Permutation Symmetry

![Neuron weight norms before and after permutation matching](assets/scale_vs_permutation.png)

> First-layer per-neuron $\ell_2$ norms of two independently trained SGD MLPs: unmatched ($\rho \approx 0.02$, left) vs. after Hungarian weight matching ($\rho \approx 0.71$, right).

### Optimiser-Dependent Mergeability & Loss Landscapes (4×2 Comparison)

> Top row: test loss along $\lambda \in [0, 1]$ for naive weight merging (blue), permutation-aligned weight merging (green), and prediction-space ensembling (orange). Bottom row: 2-D loss slice spanned by $\Theta^A \to \hat{\Theta}^B$ (solid cyan) vs. unaligned $\Theta^A \to \Theta^B$ (dashed magenta).

| SGD | GD (Full-Batch) | L-BFGS | K-FAC |
| :---: | :---: | :---: | :---: |
| ![SGD merging](assets/optimisers/sgd_merge.png) | ![GD merging](assets/optimisers/gd_merge.png) | ![L-BFGS merging](assets/optimisers/lbfgs_merge.png) | ![K-FAC merging](assets/optimisers/kfac_merge.png) |
| ![SGD landscape](assets/optimisers/sgd_landscape.png) | ![GD landscape](assets/optimisers/gd_landscape.png) | ![L-BFGS landscape](assets/optimisers/lbfgs_landscape.png) | ![K-FAC landscape](assets/optimisers/kfac_landscape.png) |

### Multi-Seed Loss Barriers: SGD vs. K-FAC

![Naive and post-permutation loss barriers for SGD and K-FAC](assets/sgd_vs_kfac_barriers.png)

> Loss barriers across random initialisations before (left) and after (right) permutation matching. K-FAC reaches lower barriers in both regimes, while permutation alignment delivers a much larger relative drop for SGD (`~0.273 → ~0.012`).

### Merging Models Trained on Disjoint Data

![Minimum permutation-merged loss vs data leakage fraction](assets/data_leakage_merging.png)

> Models trained on complementary MNIST splits (`0–4` vs. `5–9`) with increasing shared-data overlap ("leakage"). Disjoint models (`0%`) merge poorly, whereas ~10% overlap dramatically narrows the gap to the full-data baseline.

---

## Repository Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── mlp_merge_utils.py      # MLP, training, Hungarian matching, interpolation & barrier utils
│   └── torch_kfac/             # K-FAC second-order optimiser implementation
├── notebooks/
│   ├── 01_mode_connectivity_and_bezier.ipynb        # Permutation matching, Bézier curves, OT check
│   ├── 02_scale_vs_permutation_symmetry.ipynb       # Per-neuron norm correlation pre/post matching
│   ├── 03_optimiser_comparison_and_landscapes.ipynb # SGD, GD, L-BFGS, Adam & K-FAC 2-D landscapes
│   ├── 04_sgd_vs_kfac_barriers.ipynb                # Multi-seed SGD vs K-FAC barrier distributions
│   ├── 05_full_data_merging.ipynb                   # Full-MNIST permutation merging experiments
│   └── 06_disjoint_data_leakage_merging.ipynb       # Disjoint split (0-4 vs 5-9) overlap sweep
├── assets/                     # Curated figures rendered in this README
│   └── optimisers/             # 4x2 optimiser merging & landscape panels
├── Paper/                      # Full Oxford M.Sc. Special Topic LaTeX source & figures
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt
# or install src/ in editable mode:
pip install -e .
```

All notebooks in `notebooks/` have saved outputs stripped for cleanliness and automatically download MNIST via `torchvision` into `data/` (gitignored) when executed. The full paper source is in [`Paper/special_topic_template.tex`](Paper/special_topic_template.tex).

## Acknowledgements

- Course: *Theories of Deep Learning (C6.5)*, Mathematical Institute, University of Oxford (Prof. Jared Tanner).
- `src/torch_kfac/` provides the PyTorch Kronecker-Factored Approximate Curvature (K-FAC) optimiser used in the curvature-informed optimisation experiments.
