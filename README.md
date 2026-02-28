# Thesis Reproduction Workspace (IRENE)

This repository is organized to reproduce and extend experiments around:

> **IRENE** — *A transformer-based representation-learning model with unified processing of multimodal input for clinical diagnostics* (Nature BME, 2023)

## 1) Current Status

- ✅ IRENE source code cloned into `IRENE/`
- ✅ Python 3.12 virtual environment created in `.venv`
- ✅ Multiple multimodal datasets downloaded under `datasets/`
- ✅ Added dataset-preparation scripts to convert multimodal VQA datasets into IRENE-compatible format
- ✅ Added a full **training script** (`IRENE/train_irene.py`)
- ✅ Added `experiments/` folder for experiment artifacts and logs

## 2) Repository Layout

```text
thesis/
├── .venv/                         # Python 3.12 environment
├── README.md
├── experiments/                   # global experiment notes/logs
├── datasets/
│   ├── covid-chestxray-dataset/
│   ├── vqa-rad/                   # saved HF dataset
│   ├── path-vqa/                  # saved HF dataset
│   ├── slake/                     # saved HF dataset metadata
│   └── medical-cxr-vqa/           # additional medical VQA metadata
└── IRENE/
    ├── models/
    ├── irene.py                   # original inference script
    ├── train_irene.py             # NEW: training script
    ├── tools_prepare_covid_sample.py
    ├── tools_prepare_vqa_multimodal.py
    ├── data/
    │   ├── covid_images/
    │   ├── covid_sample.pkl
    │   ├── vqa_rad_images/
    │   ├── vqa_rad_train.pkl
    │   ├── vqa_rad_val.pkl
    │   └── vqa_rad_test.pkl
    └── experiments/
        └── smoke_vqarad/
            └── best_model.pth
```

## 3) Environment Setup

From `thesis/`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch torchvision pandas scikit-image scikit-learn matplotlib pillow tqdm ml-collections datasets pyarrow
```

## 4) Datasets (Multimodal)

Downloaded datasets include:

1. **COVID Chest X-ray Dataset**
   - image + metadata/clinical fields
2. **VQA-RAD**
   - image + question + answer
3. **Path-VQA**
   - image + question + answer

> Note: The original IRENE paper uses proprietary clinical multimodal data (CXR + unstructured complaint/history + structured labs/demographics) and internal curation. Public datasets are used here for reproducible approximation.

## 5) Converting Datasets to IRENE Format

### VQA-RAD -> IRENE format

```bash
source .venv/bin/activate
python IRENE/tools_prepare_vqa_multimodal.py \
  --dataset_disk_path datasets/vqa-rad \
  --out_data_dir IRENE/data/vqa_rad_images \
  --prefix IRENE/data/vqa_rad
```

This generates:

- `IRENE/data/vqa_rad_train.pkl`
- `IRENE/data/vqa_rad_val.pkl`
- `IRENE/data/vqa_rad_test.pkl`
- corresponding PNG images in `IRENE/data/vqa_rad_images/`

### COVID sample conversion

```bash
source .venv/bin/activate
python IRENE/tools_prepare_covid_sample.py \
  --src datasets/covid-chestxray-dataset \
  --out-data-dir IRENE/data/covid_images \
  --out-pkl-prefix IRENE/data/covid_sample \
  --limit 600
```

## 6) Training IRENE

Run from `thesis/IRENE`:

```bash
source ../.venv/bin/activate
python train_irene.py \
  --train_pkl data/vqa_rad_train.pkl \
  --val_pkl data/vqa_rad_val.pkl \
  --img_dir data/vqa_rad_images \
  --epochs 10 \
  --batch_size 16 \
  --out_dir experiments/vqa_rad_run1
```

Output:

- Best checkpoint at `experiments/<run_name>/best_model.pth`
- Per-epoch train/validation loss + validation AUROC in console logs

## 7) Smoke Test Completed

A one-epoch smoke run was completed successfully:

- Command: `train_irene.py` on VQA-RAD prepared split
- Result: training + validation executed end-to-end
- Checkpoint: `IRENE/experiments/smoke_vqarad/best_model.pth`

## 8) Experiment Tracking Convention

Store each experiment under:

- `IRENE/experiments/<dataset>_<date>_<tag>/`

Recommended files in each run folder:

- `config.json` (all hyperparameters)
- `train.log`
- `metrics.csv`
- `best_model.pth`
- `notes.md` (what changed and why)

## 9) Important Reproducibility Notes

- Original paper’s exact dataset and annotations are not publicly available.
- Current public-dataset pipeline is a reproducible approximation for methodology validation.
- VQA-derived labels are heuristic mappings to IRENE’s 8 disease slots.
- For strict result reproduction, obtain official dataset splits/checkpoints from authors if available.

## 10) Collaboration Checklist

When a collaborator joins:

1. Clone repo
2. Create Python 3.12 venv
3. Install requirements
4. Run one smoke experiment
5. Start new experiments under `IRENE/experiments/` with clear naming

---

## 11) Latest GPU Experiment Runs (Branch: `exp/vqarad-pathvqa-run1`)

All runs were executed on **GPU (`cuda:0`, RTX 3060)** with mixed precision (`--amp`).

| Run | Dataset | Epochs | Batch | Best Val AUROC | Checkpoint |
|---|---|---:|---:|---:|---|
| vqarad_run1 | VQA-RAD | 3 | 16 | 0.8121 | `experiments/irene_runs/vqarad_run1/best_model.pth` |
| pathvqa_run1 | Path-VQA | 2 | 12 | 0.3757 | `experiments/irene_runs/pathvqa_run1/best_model.pth` |
| mimic_run1 | MIMIC-CXR (itsanmolgupta) | 2 | 12 | 0.6284 | `experiments/irene_runs/mimic_run1/best_model.pth` |
| rexgradient_run1 | ReXGradient-160K | 2 | 12 | 0.7785 | `experiments/irene_runs/rexgradient_run1/best_model.pth` |

Structured summary CSV:

- `experiments/results_summary.csv`

### Requested additional datasets

- `itsanmolgupta/mimic-cxr-dataset` ✅ downloaded and used in run `mimic_run1`
- `rajpurkarlab/ReXGradient-160K` ✅ downloaded (with HF token access) and used in run `rexgradient_run1`

If needed, we can next add:

- full `requirements.txt`
- evaluation script for test split
- experiment registry (CSV/JSONL)
- optional Weights & Biases logging

## 12) Sequential Re-run (All Datasets, 1-epoch quick benchmark)

Runs executed one-by-one on GPU to avoid overload.

| Dataset | Best Val AUROC | Last Val Loss | Run Dir |
|---|---:|---:|---|
| vqarad | 0.8460526204385742 | 0.047180364053929225 | `experiments/rerun_mm-modality-dropout_vqarad` |
| pathvqa | 0.4840380496518321 | 0.1050416020443663 | `experiments/rerun_mm-modality-dropout_pathvqa` |
| mimic | 0.4719631128028747 | 0.3125756271183491 | `experiments/rerun_mm-modality-dropout_mimic` |
| rexgradient | 0.5648563352564419 | 0.4113319758325815 | `experiments/rerun_mm-modality-dropout_rexgradient` |

Raw CSV: `experiments/rerun_mm-modality-dropout_all_datasets.csv`

### Modality importance ablation (drop impact)

| Dataset | Config | Best Val AUROC | Last Val Loss |
|---|---|---:|---:|
| vqarad | no_dropout | 0.8450377472977167 | 0.047583507373929024 |
| vqarad | drop30_text_image | 0.8460526204385742 | 0.047180364053929225 |
| vqarad | drop30_all_modalities | 0.26320970564163354 | 0.048195394163485616 |
| pathvqa | no_dropout | 0.47633198476507016 | 0.10518918698653579 |
| pathvqa | drop30_text_image | 0.4840380496518321 | 0.1050416020443663 |
| pathvqa | drop30_all_modalities | 0.5082130928424786 | 0.10567486321087927 |
| mimic | no_dropout | 0.4815149153552744 | 0.31353112030774355 |
| mimic | drop30_text_image | 0.4719631128028747 | 0.3125756271183491 |
| mimic | drop30_all_modalities | 0.4777862797380082 | 0.3113235328346491 |
| rexgradient | no_dropout | 0.5977424349937638 | 0.41327388025820255 |
| rexgradient | drop30_text_image | 0.5648563352564419 | 0.4113319758325815 |
| rexgradient | drop30_all_modalities | 0.5869129747841887 | 0.4133431017398834 |

Configs: `no_dropout`, `drop30_text_image`, `drop30_all_modalities` (includes structured modality drop).

## 13) Full-scale sequential experiments (all datasets, one-by-one GPU queue)

- Approach used on this branch: **Modality dropout**
- Training plan: **10 epochs**, full train/val splits (no sample caps), sequential GPU runs

| Dataset | Best Val AUROC | Last Val Loss | Run Dir |
|---|---:|---:|---|
| vqarad | 0.979903303271873 | 0.02421256495804033 | `experiments/fullscale_mm-modality-dropout_vqarad` |
| pathvqa | 0.7717731400680135 | 0.06448478609323502 | `experiments/fullscale_mm-modality-dropout_pathvqa` |
| mimic | 0.6973541684846617 | 0.1965760994412585 | `experiments/fullscale_mm-modality-dropout_mimic` |
| rexgradient | 0.8246623977220264 | 0.15575255512421626 | `experiments/fullscale_mm-modality-dropout_rexgradient` |

Raw CSV: `experiments/fullscale_mm-modality-dropout_all_datasets.csv`

### Modality importance (full-scale ablation)

| Dataset | Config | Best Val AUROC | Last Val Loss |
|---|---|---:|---:|
| vqarad | no_dropout | 0.984710520348178 | 0.02267229789867997 |
| vqarad | drop30_text_image | 0.979903303271873 | 0.02421256495804033 |
| vqarad | drop30_all_modalities | 0.9437016298312023 | 0.022075969616279882 |
| pathvqa | no_dropout | 0.8088488341221833 | 0.050293902482371776 |
| pathvqa | drop30_text_image | 0.7717731400680135 | 0.06448478609323502 |
| pathvqa | drop30_all_modalities | 0.6334815797128457 | 0.06570372098591179 |
| mimic | no_dropout | 0.7459067526731019 | 0.1855771552079809 |
| mimic | drop30_text_image | 0.6973541684846617 | 0.1965760994412585 |
| mimic | drop30_all_modalities | 0.7168449532238559 | 0.19878798513533827 |
| rexgradient | no_dropout | 0.8762762726562893 | 0.1333328164322023 |
| rexgradient | drop30_text_image | 0.8246623977220264 | 0.15575255512421626 |
| rexgradient | drop30_all_modalities | 0.8650334598158032 | 0.14020011200943214 |

Raw CSV: `experiments/fullscale_modality_ablation_all_datasets.csv`
