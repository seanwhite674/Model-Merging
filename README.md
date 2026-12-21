# Mode Connectivity and Model Merging under Different Optimisation Algorithms

> Repository for my Special Topic project (*Theories of Deep Learning*, C6.5) completed as part of my M.Sc. in Mathematical Modelling and Scientific Computing at the University of Oxford, in which I received a **Distinction**.

📄 **[Read the full report (PDF)](https://seanwhite674.github.io/docs/model-merging-report.pdf)**

Model ensembling improves accuracy, but running multiple neural networks at inference time is expensive. **Weight-space model merging** averages two independently trained networks into one — yet naive averaging usually hits a high-loss barrier because hidden neurons can be learned in arbitrary orders. This project explores when two networks actually *can* be merged cleanly, running four targeted experiments across **four optimisers** (SGD, full-batch GD, L-BFGS, K-FAC), **neuron symmetries**, and **disjoint training data** on MNIST.

---

## At a Glance

| Experiment | Question | Key Takeaway |
|---|---|---|
| **Scale vs. permutation** | Are weight mismatches caused by neuron scale or ordering? | Ordering dominates: norm correlation jumps from $\rho \approx 0.02$ to $\rho \approx 0.71$ after alignment |
| **Optimiser showdown** | How do SGD, GD, L-BFGS & K-FAC reshape loss landscapes? | Permutation matching cuts barriers for all four; SGD matches prediction-space ensembling |
| **SGD vs. K-FAC barriers** | Does curvature-aware training produce easier-to-merge minima? | K-FAC has lower barriers both before (`~0.185` vs. `~0.273`) and after (`~0.007` vs. `~0.012`) alignment |
| **Disjoint data merging** | Can models trained on `0–4` and `5–9` merge? | Not at 0% overlap — but **~10% shared data** unlocks sharp merging gains |

---

## Key Experiments & Visual Walkthrough

### 1. Permutation Symmetry & Curved Mode Connectivity

Permuting the hidden units of a ReLU MLP ($W_1 \mapsto P W_1$, $W_2 \mapsto W_2 P^\top$) leaves the function it computes completely unchanged. Before interpolating two independently trained models $\Theta^A$ and $\Theta^B$, we align them purely in weight space using the Hungarian algorithm:

$$
P^\star = \arg\max_{P \in \mathcal{S}_h} \bigl\langle P,\; W_1^A (W_1^B)^\top \bigr\rangle_F.
$$

![Permutation-aware weight-space merging diagram](assets/permutation_merging_diagram.png)

> Hidden units of model $B$ are matched to model $A$ by solving a linear assignment problem, then linearly interpolated in weight space.

Even when a straight line between two unaligned minima climbs over a high-loss hill, a curved low-loss valley often connects them:

![Linear interpolation vs optimised quadratic Bézier curve](assets/bezier_mode_connectivity.png)

> 2-D loss-landscape slice between two independently trained minima (A and B): the straight line (dashed) crosses a loss barrier, while an optimised quadratic Bézier curve (solid white) travels through a flat low-loss valley.

### 2. Experiment 1 — Permutation Dominates Scale Symmetry

In principle, ReLU networks have both permutation *and* rescaling symmetries. Comparing first-layer neuron $\ell_2$ norms shows which one actually separates independently trained SGD solutions:

![Neuron weight norms before and after permutation matching](assets/scale_vs_permutation.png)

> Per-neuron $\ell_2$ norms of two SGD MLPs: virtually uncorrelated before alignment ($\rho \approx 0.02$, left), strongly correlated after Hungarian matching ($\rho \approx 0.71$, right).

### 3. Experiment 2 — Optimiser Showdown: SGD vs. GD vs. L-BFGS vs. K-FAC

Small-batch SGD stays inside flatter, lower-variability basins than full-batch GD (where the mini-batch noise constraint vanishes):

![Non-uniformity and sharpness across batch sizes and learning rates](assets/sharpness_and_nonuniformity.png)

> On 1,000 MNIST samples (batch size $10^3$ = full-batch GD), larger batches push solutions to sharper, less uniform minima across learning rates.

We then compare naive averaging (blue), permutation-aligned merging (green), and prediction-space ensembling (orange) alongside the corresponding 2-D loss landscapes across all four optimisers:

| SGD | GD (Full-Batch) | L-BFGS | K-FAC |
| :---: | :---: | :---: | :---: |
| ![SGD merging](assets/optimisers/sgd_merge.png) | ![GD merging](assets/optimisers/gd_merge.png) | ![L-BFGS merging](assets/optimisers/lbfgs_merge.png) | ![K-FAC merging](assets/optimisers/kfac_merge.png) |
| ![SGD landscape](assets/optimisers/sgd_landscape.png) | ![GD landscape](assets/optimisers/gd_landscape.png) | ![L-BFGS landscape](assets/optimisers/lbfgs_landscape.png) | ![K-FAC landscape](assets/optimisers/kfac_landscape.png) |

> Top row: test loss along $\lambda \in [0, 1]$ for naive merging (blue), permutation-aligned merging (green), and ensembling (orange). Bottom row: 2-D loss slice showing the aligned path $\Theta^A \to \hat{\Theta}^B$ (solid cyan) vs. unaligned $\Theta^A \to \Theta^B$ (dashed magenta).

### 4. Experiment 3 — Multi-Seed Loss Barriers: SGD vs. K-FAC

Repeating the comparison across multiple random initialisations isolates whether curvature-aware optimisation (K-FAC) reliably lands in more mergeable regions than SGD:

![Naive and post-permutation loss barriers for SGD and K-FAC](assets/sgd_vs_kfac_barriers.png)

> Loss barriers before (left) and after (right) permutation matching. K-FAC attains lower barriers in both regimes, while SGD sees a larger relative drop from alignment (`~0.273 → ~0.012` vs. `~0.185 → ~0.007`).

### 5. Experiment 4 — Merging Models Trained on Disjoint Data (`0–4` vs. `5–9`)

If model A only ever sees digits `0–4` and model B only sees `5–9`, we sweep the fraction of shared training data ("leakage") to see how much overlap permutation-based merging actually needs:

![Minimum permutation-merged loss vs data leakage fraction](assets/data_leakage_merging.png)

> Completely disjoint models (`0%` overlap) fail to merge even after alignment — yet just **~10% shared data** brings the merged loss dramatically closer to a single model trained on the full dataset.

---

## Repository Structure

```text
.
├── src/            # MLP utilities, Hungarian matching, barrier helpers & K-FAC optimiser
├── notebooks/      # 6 clean, numbered experiment notebooks (outputs stripped)
├── assets/         # Curated figures & 4x2 optimiser panels used in this README
├── docs/           # Compiled paper PDF
├── Paper/          # Full Oxford M.Sc. Special Topic LaTeX source & proofs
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

All notebooks download MNIST automatically into `data/` (gitignored). Full linear-stability theorems and derivations are in [`Paper/special_topic_template.tex`](Paper/special_topic_template.tex). `src/torch_kfac/` provides the PyTorch K-FAC optimiser used in the curvature-informed experiments.
