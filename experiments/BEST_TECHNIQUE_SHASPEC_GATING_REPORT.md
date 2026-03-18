# Best Technique Report: Phase A (ShaSpec + Gating)

## 1) Detailed Methodology

### 1.1 Baseline reference (base IRENE paper setup)
The baseline model follows the IRENE multimodal pipeline with image, text, and structured clinical features for multi-label disease prediction. In baseline training, all modalities are treated with fixed fusion behavior and optimized with standard multi-label classification loss.

### 1.2 Proposed best technique: Phase A (ShaSpec + Gating)
Phase A combines two ideas:

1. **Modality-wise gating**
   - Learns per-modality gates \(g_I, g_T, g_S\in[0,1]\) from modality availability.
   - Scales each modality stream before fusion:
     - image \(\tilde{I}=g_I I\)
     - text \(\tilde{T}=g_T T\)
     - structured \(\tilde{S}=g_S S\)

2. **ShaSpec-style shared/specific representation modeling**
   - For each modality, learns:
     - a **shared** representation (cross-modality common signal)
     - a **specific** representation (modality-private signal)
   - Adds auxiliary regularization to make this decomposition meaningful.

### 1.3 What is implemented in code
Implementation branch/trainer:
- Branch: `feat/phaseA-shaspec-gating`
- Main script: `IRENE/train_shaspec_gating.py`

Key components implemented:
- `Gater` network (modality-presence -> gates)
- `ShaSpecHeads` for shared/specific feature extraction
- Auxiliary objectives:
  - **Alignment loss** on shared features between available modality pairs
  - **Domain loss** (modality classification on specific features)
  - **Orthogonality loss** between shared and specific features
- Total training objective:

\[
\mathcal{L} = \mathcal{L}_{cls} + \lambda_{align}\mathcal{L}_{align} + \lambda_{domain}\mathcal{L}_{domain} + \lambda_{orth}\mathcal{L}_{orth}
\]

Default weights used in our runs:
- `align_w = 0.15`
- `domain_w = 0.05`
- `orth_w = 0.02`

---

## 2) Detailed Experiments Conducted

### 2.1 Phase A full-scale (4 datasets, 50 epochs)
Run artifact:
- `experiments/phaseA_shaspec_gating_50ep/phaseA_shaspec_gating_50ep_all_datasets.csv`

Datasets:
- VQA-RAD
- PathVQA
- MIMIC
- ReXGradient

Protocol:
- Full train/val splits
- Batch size 12
- `num_workers=0` (stability)
- 50 epochs

### 2.2 Phase A long-run (targeted: MIMIC + ReXGradient, 150 epochs)
Run artifact:
- `experiments/phaseA_shaspec_gating_longrun_mimic_rex/phaseA_shaspec_gating_longrun_mimic_rex.csv`

Datasets:
- MIMIC
- ReXGradient

Protocol:
- Full train/val splits
- Batch size 12
- `num_workers=0`
- 150 epochs

---

## 3) Comparison with Base Paper

Baseline artifact:
- `experiments/fullscale_vqarad-pathvqa-run1_all_datasets.csv`

### 3.1 Baseline vs Gating(50ep) vs Phase A(50ep)

| Dataset | Baseline AUC | Gating 50ep AUC | Phase A (ShaSpec+Gating 50ep) AUC | Δ Phase A vs Baseline |
|---|---:|---:|---:|---:|
| VQA-RAD | 0.9867 | 0.9537 | 0.9760 | -0.0107 |
| PathVQA | 0.8168 | 0.8491 | 0.9126 | +0.0958 |
| MIMIC | 0.7382 | 0.7779 | 0.7975 | +0.0593 |
| ReXGradient | 0.8948 | 0.8695 | 0.9070 | +0.0122 |

Average AUC:
- Baseline: **0.8591**
- Gating (50ep): **0.8626**
- Phase A (50ep): **0.8983**

### 3.2 Long-run targeted check (150 epochs)

| Dataset | Baseline AUC | Phase A 50ep | Phase A 150ep | Δ 150ep vs Baseline |
|---|---:|---:|---:|---:|
| MIMIC | 0.7382 | 0.7975 | 0.7975 | +0.0593 |
| ReXGradient | 0.8948 | 0.9070 | 0.9261 | +0.0313 |

---

## 4) Why and How This Technique Is Better

### 4.1 Why it performs better
Phase A improves over baseline because it addresses two core failure modes of missing-modality learning simultaneously:

1. **Reliability adaptation (Gating):**
   - The model does not treat all modalities equally when some are absent/noisy.
   - Gates reduce harmful contribution from weak/missing streams.

2. **Representation disentanglement (ShaSpec):**
   - Shared features capture cross-modality disease signal.
   - Specific features preserve modality-unique evidence.
   - Alignment/domain/orthogonality losses reduce feature collapse and modality interference.

### 4.2 How improvement appears in results
- Strong gains on **PathVQA** and **MIMIC** indicate improved robustness/generalization under heterogeneity and missingness.
- **ReXGradient** improves beyond baseline and further benefits from long-run training (150 epochs).
- Only slight drop on **VQA-RAD**, likely due to near-ceiling baseline performance where improvements are harder.

### 4.3 Practical thesis conclusion
For comparison against the base IRENE paper, **Phase A (ShaSpec + Gating)** is the best overall technique in this project:
- best overall average AUC,
- best on 3/4 datasets,
- and strongest long-run gain on ReXGradient.

---

## 5) Branch and GitHub Status

This report is created in dedicated documentation branch:
- `docs/best-technique-shaspec-gating`

Once pushed, this branch can be merged via PR to include a focused “best technique” narrative in the repository.
