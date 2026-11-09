# ToothGenNet Alignment

Code and analysis pipeline for **Neural Residual Correction for 3D Tooth Point Cloud Canonicalization**. The repository implements seven classical, neural, and hybrid methods for mapping an arbitrary upper-tooth point cloud into a canonical pose, along with the full evaluation pipeline used in the manuscript.

Part of the [**ToothGenNet**](https://github.com/superbijk/toothgennet) research series. See the umbrella project page for the full list of related repositories, citations, and license information.

<p align="center"><img src="docs/figures/figure_1_task_overview.png" alt="Task overview" width="600"></p>

The best method, **gPCA-rPointNet**, achieves a Chamfer Distance to per-sample ground truth of **0.62 ± 2.43 × 10⁻³** and a mean geodesic rotation error of **3.3 ± 14.5°** on the 3DTeethSeg validation split, with 98.2% of predictions below 15° of rotation error. The same pipeline canonicalizes an independent external set of 1,465 upper first molars without retraining.

## Repository layout

```
alignment/
├── config_loader.py              # YAML-backed config singleton
├── models/
│   ├── networks/                 # build_model() registry (one file per class)
│   ├── losses/                   # SE(3) composition + Chamfer
│   └── training/                 # training loop, dataset, inference
├── scripts/
│   ├── experiments/              # train_model.py, evaluate.py, ablations
│   ├── analysis_model/           # analyze.py, aggregate_results.py
│   ├── manuscript/               # figure scripts (fig_*.py)
│   └── release/                  # build_release_zip.sh (package instance.zip)
├── app/                          # Flask web app
└── utils/                        # preprocessing, registration, transforms, metrics
instance/                         # Runtime bundle (unzipped from instance.zip, see below)
├── config/                       # YAML configs
├── datasets/processed/           # Canonicalized HDF5 files
├── sessions/                     # Trained checkpoints + metrics + eval records
└── analysis/model_alignment/     # Aggregated CSVs, figures, reports
```

## Data and runtime bundle

The training set is derived from the public 3DTeethSeg dataset (9,060 upper-tooth point clouds from 891 patients across seven FDI classes, U1–U7). The external evaluation set contains 1,465 upper first molars from an independent clinical study. The preprocessed HDF5 files used by the code ship inside `instance.zip` and live at `instance/datasets/processed/`. The raw 3DTeethSeg release is not redistributed; see the 3DTeethSeg challenge page for access.

**`instance.zip` download:** [Google Drive folder](https://drive.google.com/drive/folders/19OIipPxYQS6iluyOk3x56iSs0pCMn0an?usp=sharing). The archive contains the trained checkpoints, processed HDF5 datasets, per-session evaluation records, and aggregated analysis CSVs. Download it and unzip at the repository root so its contents live at `<repo>/instance/`.

## Quick start

1. **Clone this repository.**
2. **Download and unpack `instance.zip`** from the Google Drive folder above; unzip at the repository root.
3. **Create the conda environment and activate it:**

```bash
conda env create -f environment.yml
conda activate gen3d
```

On a machine without a CUDA GPU, set `device.cuda: false` in `instance/config/webapp.yaml` (and in any per-session `config.yaml` you intend to re-run) before launching.

## Usage

### Train or load a method

A single entry point dispatches classical (`icp`, `icppca`), neural (`pointnet`, `pointnet2`, `pointnetvae`, `pointnetlk`), and hybrid (`pointnet_icppca`, `pcaicp_pointnet`, `pcaicp_pointnet_refine`) methods.

```bash
python alignment/scripts/experiments/train_model.py pointnet
python alignment/scripts/experiments/train_model.py pcaicp_pointnet_refine
python alignment/scripts/experiments/train_model.py icp
python alignment/scripts/experiments/train_model.py --list
```

Each run writes a session directory under `instance/sessions/{timestamp}__model_{name}/` containing the config, checkpoints, metrics, and per-sample evaluation records.

### Evaluate and aggregate across methods

```bash
python -m alignment.scripts.analysis_model.analyze \
    --methods icp,icppca,pointnet,pointnetlk,pointnet_icppca,pcaicp_pointnet,pcaicp_pointnet_refine \
    --datasets training,fdi16
python -m alignment.scripts.analysis_model.aggregate_results
```

Outputs land in `instance/analysis/model_alignment/` (per-sample pose errors, bootstrap confidence intervals, statistical tests, and `aggregated_stats.csv` — the canonical source for every number in the manuscript).

### Regenerate figures

The figure-generation scripts live at `alignment/scripts/manuscript/fig_*.py`. They read `aggregated_stats.csv` and related CSVs from `instance/analysis/model_alignment/` and write PNGs to `instance/analysis/model_alignment/figures/`:

```bash
python alignment/scripts/manuscript/fig_rotation_error.py
python alignment/scripts/manuscript/fig_cd_progression.py
python alignment/scripts/manuscript/fig_training_curves.py
```

### Web app

A Flask app visualizes every registered method interactively on arbitrary dataset samples or uploaded meshes. The user picks a template (U1-U7), a method, and a tooth, and the viewer overlays the aligned mesh (red) on the canonical template (blue) while the side panel reports per-stage vertex statistics and CD Template.

```bash
./run.sh webapp --port 5050
```

Available model sessions are listed in `instance/config/webapp.yaml`.

<p align="center"><img src="docs/figures/suppl_figure_5_webapp_alignment.png" alt="Webapp screenshot" width="600"></p>

## Results

Chamfer Distance reported in ×10⁻³ (mean ± SD); rotation error in degrees on the validation split.

| Method | CD Target (val) | CD Template (val) | CD Template (FDI16) | Rotation error |
|---|---:|---:|---:|---:|
| ICP | 3.05 ± 6.86 | 10.23 ± 7.19 | 26.96 ± 37.56 | 20.4 ± 33.1 |
| PCA | 1.60 ± 2.42 | 7.63 ± 4.93 | 4.11 ± 3.12 | 32.4 ± 64.2 |
| PointNet | 2.66 ± 2.97 | 8.50 ± 4.69 | 6.39 ± 3.89 | 13.5 ± 19.7 |
| PointNetLK | 131.35 ± 273.35 | 121.44 ± 238.45 | 178.77 ± 561.31 | 114.8 ± 45.8 |
| rPointNet | 1.71 ± 3.65 | 8.24 ± 5.54 | 4.21 ± 3.22 | 11.4 ± 37.8 |
| gPCA | 0.74 ± 2.68 | 7.39 ± 4.91 | 4.09 ± 3.27 | 5.9 ± 19.3 |
| **gPCA-rPointNet** | **0.62 ± 2.43** | **7.57 ± 5.27** | 4.22 ± 4.03 | **3.3 ± 14.5** |

Per-axis rotation error on the training validation set (mesio-distal, bucco-lingual, occluso-gingival):

<p align="center"><img src="docs/figures/suppl_figure_2_peraxis_rotation.png" alt="Per-axis rotation error" width="600"></p>

Alignment quality at four CD Template bins across all six methods (PointNetLK excluded) on the training validation set:

<p align="center"><img src="docs/figures/suppl_figure_3_cd_progression_all.png" alt="Alignment quality grids across CD Template bins" width="600"></p>

## Notes

PCA pre-alignment now considers proper rotations only (det +1); earlier versions could return a mirror image for near-symmetric teeth.
