# 🐛 Silkworm Per-Larva Segmentation & Disease Detection

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Architecture: 4-Tier](https://img.shields.io/badge/Design-4--Tier%20Modular-success)](docs/PROJECT_STRUCTURE.md)

Given a photo of silkworm larvae (e.g. on a production line), the system **segments every larva individually — even when larvae touch or overlap — and diagnoses each larva as Healthy or Grasserie**.

---

## 📌 Approach

- **VM-UNet (Visual Mamba) + spatial embeddings** (Neven et al., 2019): one shared encoder–decoder with per-pixel outputs:
  - **Body**: larva vs. background
  - **Disease**: Grasserie vs. Healthy for every larva pixel
  - **Offset, σ, seed**: every pixel points to the centre of *its* larva, so the pieces of one larva hidden by a leaf can still agree on one centre
- **Per-larva post-processing**: pixels are clustered around seeds (`cluster_spatial_embeddings`, no watershed) → one region per larva → mean disease probability → diagnosis per larva. One larva = one id, even when a leaf hides it into several pieces.
- **Joint loss**: body (BCE + Dice) + disease (BCE inside the body only) + spatial-embedding loss (instance, variance and seed terms). Ignore regions carry no loss.
- **Earlier pipeline (B1)**: body + boundary + disease with watershed; kept only to reproduce older reports and as an ablation.
- **Current research**: architecture variants of the baseline (`experiments/multitask_vmunet_arch`: separate decoder, deeper encoder stage, global attention) with the loss, data and training unchanged, to handle **overlapping and occlusion**. Direction after the 18/11 meeting: stay with the current best variant, try inserting a transformer layer into the architecture, compare computation cost (parameters, FLOPs, inference speed, GPU memory) and compare with prior work; details in the newest file of [`meetings/`](meetings/).
- **Data**: SAM 3 turns YOLO boxes into pixel masks; an augmentation pipeline composes realistic scenes with several overlapping healthy and diseased larvae, leaf occlusion and photometric changes, and records an instance map + class map per image. Real dense photos (no disease label) are mixed in during training.
- **Evaluation per larva**: separation F1 (IoU ≥ 0.5), diagnosis accuracy, end-to-end F1 (separated *and* correctly diagnosed), Grasserie recall.

---

## 🏗️ Repository Layout

```text
Silkworm_Segmentation/
├── models/                  # [TIER 1] Upstream backbones (do not edit): vmunet, sam3, silkynet (+ untracked reference copies: AdelaiDet, SpatialEmbeddings)
├── src/                     # [TIER 2] Shared code
│   ├── dataset_instance.py  #   Per-larva dataset (body / disease / instance maps; mixed v3 + dense photos)
│   ├── dataset_multitask.py #   Legacy image-level dataset
│   ├── losses.py            #   SpatialEmbeddingLoss, BodyDiseaseLoss, InstanceMultiTaskLoss (+ legacy losses)
│   └── metrics.py           #   cluster_spatial_embeddings, split_instances, per-larva matching & metrics
├── experiments/             # [TIER 3] One folder per experiment
│   ├── multitask_vmunet_spatialonly/  #   ⭐ Baseline: VM-UNet + spatial embedding
│   ├── multitask_vmunet_arch/         #   ⭐ Architecture variants of the baseline (branch, deep3, attn, ...)
│   ├── multitask_vmunet/              #   B1: body + boundary + disease with watershed (older reports)
│   ├── multitask_vmunet_disc/ , _spatialemb/   #   E1, E2: ablations
│   └── solov2/                        #   SOLOv2 reference runs (dropped on 30/10)
├── runs/                    # [TIER 4] Default output of old runs (auto-generated, not committed)
├── Reports/                 # One folder per meeting: checkpoints/ (runs) + results/ (scores, images, analyses) + meeting_preparation.md
├── meetings/                # Minutes of every advisor meeting (<date>.md): decisions and action items
├── docs/                    # Learning notes (learning_roadmap.md) + the school GPU server guide (GPU_Server_Slurm_Guide.md), PROJECT_STRUCTURE.md, DATASET_STRUCTURE.md
├── logs/                    # Slurm job logs (<job-name>-<jobid>.out/.err; not committed)
├── data/                    # Datasets (not committed) — see docs/DATASET_STRUCTURE.md
│   ├── sam3_aug20k_v3/      #   ⭐ Per-larva dataset (train / valid / test / valid_real / test_real)
│   ├── dense_seg_v2/        #   ⭐ Dense multi-larva photos, per-larva masks, no disease label
│   ├── test/                #   2 dense real photos for qualitative checks (+ sam3_gt/: SAM 3 pseudo-labels of them)
│   ├── sam3_seg_v3/         #   ⭐ SAM 3 masks of the raw YOLO images (source of sam3_aug20k_v3)
│   └── raw/                 #   Original data, read-only: silkworm_yolo_bbox, dense_photos_fl_coco, silkworm_extra_yolo, silkynet
└── utils/
    ├── slurm/                   # train.sbatch (Slurm template: --time, resume, logs/) + submit.sh (creates logs/, calls sbatch)
    ├── launch_mix_runs.sh       # Queues the five mixed-data trainings as chained sbatch jobs
    ├── sam3_label_from_yolo.py  # SAM 3 masks from YOLO boxes
    ├── sam3_scan_dets.py        # Thorough SAM 3 rescan of the real images
    ├── sam3_recheck.py          # Review images: SAM 3 vs labels
    ├── augment_mixed_10k.py     # Scene composition / augmentation
    ├── build_sam3_seg_v2/       # Clean source, mask fix (fix_seg_v3.py), dataset build (build_aug20k_v3.sh)
    ├── build_dense_seg/         # Dense photos: dense_seg_v1 and the SAM 3 completion (dense_seg_v2)
    └── export_results_xlsx.py   # Fills Reports/experiment_results.xlsx from the saved scores
```

---

## ⚙️ Installation

VM-UNet needs the CUDA `selective_scan` kernel from `mamba_ssm` (~0.1 s/step instead of ~18 s). Prebuilt wheels exist only up to torch 2.4, hence the pinned versions. On the school server, light setup (venv, `pip install`, downloads) can be done on the Gateway; anything that compiles or takes real CPU time goes through `srun`. The environment is `/shared/users/<USER>/user_NVTT/envs/silk`; `train.sbatch` calls `/shared/users/<USER>/user_NVTT/envs/silk/bin/python` by full path (override with `PY=`).
```bash
# school server: the environment is /shared/users/<USER>/user_NVTT/envs/silk; call its bin/python by full path (no activate) in srun/sbatch
# elsewhere:     python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install --no-deps "https://github.com/state-spaces/mamba/releases/download/v2.2.2/mamba_ssm-2.2.2+cu122torch2.4cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
pip install -r requirements.txt
```

---

## 🖥️ Running on the school GPU server (Slurm)

The training server is shared (one A100-80GB for the whole group, jobs of at most 3 days) and **everything heavy must go through Slurm**: SSH only to the Gateway, never train on the Gateway, never use `tmux` for GPU work. The full rules are in `docs/GPU_Server_Slurm_Guide.md` and summarised in [CLAUDE.md §3.0](CLAUDE.md). Short version:

```bash
# from the project root, on the Gateway
SMOKE=1 TRAIN_ARGS="--arch branch --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=smoke_branch --time=00:15:00 --cpus-per-task=4 --mem=8G   # always test a small batch first
OUT_DIR=Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch \
TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=arch_branch --time=12:00:00                                  # full training (--time <= 3-00:00:00)
RESUME=auto OUT_DIR=<same> TRAIN_ARGS="<same>" bash utils/slurm/submit.sh --job-name=arch_branch_r2 --time=12:00:00   # continue after a stop
squeue -u $USER ; squeue -A <ACCOUNT> ; tail -f logs/<job-name>-<jobid>.out ; scancel <jobid>
```

`utils/slurm/train.sbatch` documents every variable (`OUT_DIR`, `TRAIN_ARGS`, `MODULE`, `RESUME`, `SMOKE`). Inside a job the GPU index is `--gpu 0`.

---

## 🚀 Quick Start

The commands below are the Python commands; on the school server run them inside a Slurm job (previous section).

```bash
# 1. Pseudo-masks with SAM 3 (raw data is in data/raw/silkworm_yolo_bbox)
python utils/sam3_label_from_yolo.py --input-yaml data/raw/silkworm_yolo_bbox/data.yaml --output-dir <out> --prompt silkworm --no-box-fallback --device cuda

# 2. Build the per-larva dataset: fix the masks with the SAM 3 rescan, then compose scenes (see docs/DATASET_STRUCTURE.md §4)
python utils/build_sam3_seg_v2/fix_seg_v3.py train valid test
bash utils/build_sam3_seg_v2/build_aug20k_v3.sh

# 3. Train the baseline (always from the project root, as a module; default data is data/sam3_aug20k_v3)
python -m experiments.multitask_vmunet_spatialonly.train --smoke-test --gpu 0
python -m experiments.multitask_vmunet_spatialonly.train --gpu 0 --train-mix v3:1 dense_v2:8 --out-dir Reports/Meeting_<date>/checkpoints/multitask_vmunet_spatialonly_mix
#    ...or an architecture variant (--arch base | deep3 | branch | attn | x0skip | deep3_tf | attn_tf)
python -m experiments.multitask_vmunet_arch.train --gpu 0 --arch branch --seed 42 --train-mix v3:1 dense_v2:8 --out-dir Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch

# 4. Evaluate per larva
python -m experiments.multitask_vmunet_spatialonly.evaluate --checkpoint Reports/Meeting_<date>/checkpoints/multitask_vmunet_spatialonly_mix/<run>/checkpoints/best.pth --split test_real
```

Each run folder is `<run>/{checkpoints/, logs/train_log.csv, config.yaml}`. Save the scores as `Reports/Meeting_<date>/results/<family>/scores/<model>/eval_<split>.txt` (+ `run.yaml`) so every score can be traced to a run and to the data it was measured on, then run `python utils/export_results_xlsx.py`.

---

## 📖 Documentation

- [**docs/PROJECT_STRUCTURE.md**](docs/PROJECT_STRUCTURE.md) — 4-tier rules and where to change what.
- [**docs/DATASET_STRUCTURE.md**](docs/DATASET_STRUCTURE.md) — datasets, formats, generation commands, known issues.
- [**CLAUDE.md**](CLAUDE.md) — guidance for AI assistants and developers, including the school-server (Slurm) rules in §3.0.
- [**docs/GPU_Server_Slurm_Guide.md**](docs/GPU_Server_Slurm_Guide.md) — the school's guide to the GPU server (Slurm), without account or password.
- [**meetings/**](meetings/) — minutes of the advisor meetings (the newest file holds the current decisions and action items).
- [**docs/learning_roadmap.md**](docs/learning_roadmap.md) — learning plan for the topics of the project.
