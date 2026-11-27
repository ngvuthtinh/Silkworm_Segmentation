# 📁 Project Structure & Architecture Guidelines — Silkworm Segmentation

> **Design philosophy**: strict separation of **upstream models** / **shared code** / **experiments** / **generated artifacts**. Each file lives in exactly one tier.

---

## 🗺️ Overview

```text
Silkworm_Segmentation/
├── models/          ← [TIER 1] Upstream model code (do not edit)
├── src/             ← [TIER 2] Shared modules (datasets, losses, metrics)
├── experiments/     ← [TIER 3] One folder per experiment
├── runs/            ← [TIER 4] Scratch folder: `--smoke-test` runs, the `solov2` cache and the default output when `--out-dir` is forgotten; real runs go to `Reports/` (all old runs deleted on 2026-11-27)
├── Reports/         ← [TIER 4] One folder per meeting: checkpoints/ (runs) + results/ (scores, images, analyses)
├── data/            ← Datasets (see DATASET_STRUCTURE.md)
├── utils/           ← Data generation, SAM 3 tools, results export, Slurm templates (utils/slurm/)
├── logs/            ← Slurm job logs (<job-name>-<jobid>.out/.err; not committed)
├── meetings/        ← Minutes of every advisor meeting (<date>.md): decisions and action items
└── docs/            ← Learning notes (learning_roadmap.md) + the school GPU server guide (GPU_Server_Slurm_Guide.md), PROJECT_STRUCTURE.md, DATASET_STRUCTURE.md
```

---

## TIER 1 — `models/`: Upstream Backbones

> 🔒 Do not edit. These folders are plain copies of the original repositories (not git submodules). Wrap them in `experiments/<exp>/model.py` instead.

```text
models/
├── vmunet/                    # VM-UNet / VMamba — only models/vmunet/models/vmunet/vmamba.py (VSSM) is used
├── sam3/                      # SAM 3, used by utils/sam3_label_from_yolo.py, sam3_scan_dets.py, sam3_recheck.py
├── silkynet/                  # Upstream Silkynet code and licence (the Silkynet data is in data/raw/silkynet)
├── AdelaiDet/                 # SOLOv2 code, used only by experiments/solov2 (reference runs; not committed)
└── SpatialEmbeddings/         # Neven 2019 reference code (not committed)
```

The two last folders are untracked reference copies; the code in `experiments/` does not import them except `AdelaiDet` through `experiments/solov2/adet_shim.py`.

---

## TIER 2 — `src/`: Shared Modules

```text
src/
├── dataset_instance.py   # InstanceSilkwormDataset → (image, body, boundary, disease, inst, valid); MixedScaleCropDataset (v3 + dense photos)
├── dataset_multitask.py  # Legacy image-level dataset (MultitaskSilkwormDataset)
├── dataset.py            # Legacy single-task datasets
├── losses.py             # InstanceMultiTaskLoss, spatial-embedding and body+disease losses, SegLoss, DiceLoss, ClsLoss (legacy)
└── metrics.py            # split_instances (watershed), cluster_spatial_embeddings, match_instances, summarize_instance_counts (+ legacy)
```

| Scenario | Where |
|---|---|
| Loss shared by several experiments | `src/losses.py` |
| Loss only one experiment needs | `experiments/<exp>/losses.py` (override) |
| Standard data loading | `src/dataset_instance.py` |
| Experiment-specific augmentation | `experiments/<exp>/dataset.py` (override) |

Override pattern:
```python
try:
    from .losses import CustomLoss       # experiment-specific version
except ImportError:
    from src.losses import CustomLoss    # shared fallback
```

---

## TIER 3 — `experiments/`

Every folder has `config.py`, `model.py`, `train.py`, `evaluate.py`, `inference.py`, `notes.md` and a `test_*.py` smoke test (the arch experiment adds `test_arch.py`).

```text
experiments/
├── multitask_vmunet_spatialonly/  # ⭐ BASELINE (E3): VM-UNet + spatial embedding, no boundary channel, no watershed
├── multitask_vmunet_arch/         # ⭐ Architecture variants of the baseline (--arch base | deep3 | branch | attn | x0skip | deep3_tf | attn_tf); same loss, data, training
│
├── multitask_vmunet/              # B1: body + boundary + disease, watershed (reproduces older reports)
├── multitask_vmunet_disc/         # E1: B1 + discriminative-loss embedding (ablation)
├── multitask_vmunet_spatialemb/   # E2: spatial embedding + boundary channel, with or without watershed (ablation)
├── solov2/                        # SOLOv2 with R50 / Mamba / VM-UNet backbones (reference runs only; dropped on 30/10)
```

Older legacy experiments (`multitask_vmunet_v1`, `multitask_swinunet`, `segfirst_vmunet`, `segfirst_swinunet`) and `models/swin_unet` were deleted on 2026-11-27: their data folders no longer existed, so they could not run; their logs may remain in `runs/`, and the code is in git history.

Experiments are independent: a new one is a **copy** of the nearest folder (so code already used for a reported run is never touched), not a subclass of it. The exception is `multitask_vmunet_arch/model.py`, which subclasses `SpatialOnlyVMUNet` and overrides only `forward` to add or split blocks.

### 🧠 Current model (`multitask_vmunet_spatialonly/model.py`)
One VSSM encoder–decoder outputs `[B, 5 + n_sigma, H, W]` (7 maps with the default `n_sigma = 2`):
1. **Body** — larva vs. background.
2. **Disease** — Grasserie probability per pixel, trained only inside the body (skipped where the disease is unknown).
3. **Offset (x, y)** — each pixel points to the centre of its larva.
4. **σ** — how tight the cluster of that larva is (`n_sigma` maps).
5. **Seed** — how close the pixel is to its larva's centre (where clustering starts).

`src/metrics.cluster_spatial_embeddings` gathers pixels around seeds into one region per larva; the mean disease probability over a region is that larva's diagnosis. The older B1 model has three maps (body, boundary, disease) and is split with `split_instances` (watershed).

---

## TIER 4 — `Reports/` (and `runs/`)

Checkpoints and results live together, one folder per meeting (the date of the meeting where the work is presented; work done between two meetings goes into the later one). From meeting 30/10 on there is **one folder per model family** (`vmunet/`, `solov2/`), not per model:

```text
Reports/Meeting_<date>/
├── meeting_preparation.md      # Vietnamese report for that meeting (what was done, results, questions); PLAN.md, research_notes/, slides_assets/ as needed
├── checkpoints/<experiment>/<YYYY-MM-DD_HH-MM-SS>/   # pass --out-dir to train.py
│   ├── config.yaml             # snapshot of the config (includes data_root)
│   ├── checkpoints/best.pth    # best validation e2e_f1
│   ├── checkpoints/last.pth
│   └── logs/train_log.csv      # losses + body_dice, inst_f1, cls_acc_matched, e2e_f1, grasserie_recall
└── results/
    ├── README.md               # folder → model → run
    ├── <family>/               # vmunet/ or solov2/
    │   ├── scores/<model>/     #   eval_<split>.txt + run.yaml (run, data, threshold) [+ seed_thr_selection.md]
    │   ├── images/             #   18 standard test images, one picture = every model of the family
    │   ├── images_dense/       #   labelled dense photos (dense_seg_v2:test)
    │   ├── data_test_photos/   #   the 2 photos of data/test (+ counts.md)
    │   └── analysis/           #   studies of one family (diagnosis, ablations, ...) with the scripts that made them
    └── comparison/             # all models together (mix_models/) + source/ (scripts)
```

Older meetings (before 30/10) use `results/<run>/eval_data_<data>/`; `utils/export_results_xlsx.py` reads every layout. Without `--out-dir`, `train.py` writes to `runs/<experiment>/<timestamp>/` (same inside layout). `Reports/` and `runs/` are in `.gitignore`: keep the scores in `results/`, in `Reports/experiment_results.xlsx` and in `experiments/<exp>/notes.md`.

`meetings/<date>.md` (the advisor's decisions) is committed; it is the source of truth for what to work on next.

---

## 📊 Which file should I modify?

| Task | File |
|---|---|
| Learning rate, batch size, epochs, loss weights, thresholds of a model | `experiments/<exp>/config.py` |
| Try an architecture change | `experiments/multitask_vmunet_arch/model.py` (new class + entry in `build_model`) and `config.py` (`ARCHS`) |
| Model outputs / backbone wrapper | `experiments/<exp>/model.py` |
| How targets are built from instance maps | `src/dataset_instance.py` |
| Loss | `src/losses.py` |
| Clustering larvae from the maps / per-larva metrics | `src/metrics.py` |
| Generate or regenerate data | `utils/build_sam3_seg_v2/` (mask fix + dataset build), `utils/build_dense_seg/`, `utils/augment_mixed_10k.py` |
| Submit a training / smoke test on the school server | `utils/slurm/submit.sh` + `utils/slurm/train.sbatch` (variables `OUT_DIR`, `TRAIN_ARGS`, `MODULE`, `RESUME`, `SMOKE`); queue several runs: copy the pattern of `utils/launch_mix_runs.sh`; scoring/figures on GPU: `utils/slurm/eval.sbatch` (variable `SCRIPT`) |
| Update the results table | `python utils/export_results_xlsx.py` → `Reports/experiment_results.xlsx` |
| Inspect a run | `Reports/Meeting_<date>/checkpoints/<experiment>/<timestamp>/` and `.../results/<family>/scores/<model>/` |
| What the advisor decided | newest `meetings/<date>.md` |

---

## 🚫 Critical Rules

- ❌ Never edit code inside `models/`.
- ❌ Never duplicate shared logic (datasets, losses, metrics) inside experiments, except by the copy-an-experiment pattern above.
- ❌ Never write checkpoints or generated images into `experiments/` or `src/`.
- ❌ Never commit `runs/`, `data/`, `Reports/` or `logs/` (enforced by `.gitignore`).
- ❌ Never run training or other heavy work on the Gateway, never use `tmux` instead of Slurm for GPU jobs, never launch a GPU job without `--time` (school rules: CLAUDE.md §3.0).
