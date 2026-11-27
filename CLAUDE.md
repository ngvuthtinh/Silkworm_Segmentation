# 🐛 CLAUDE.md — Silkworm Per-Larva Segmentation & Disease Detection

This document is the primary guidance file for AI Assistants (Claude / Antigravity) and developers working on this repository.

---

## 🎯 1. Project Goal & Overview

- **Use case**: a silkworm production line. Larvae pass under a camera; for every photo the system must **find each larva individually** — even when larvae touch or overlap — and **decide for each larva whether it is Healthy or has Grasserie disease**.
- **Primary model**: **VM-UNet** (Visual Mamba) trained as a **multi-task** network with one shared encoder–decoder and **three per-pixel outputs** (`[B, 3, H, W]`):
  1. **Body** — is this pixel part of a larva?
  2. **Boundary** — is this pixel on the contour of a larva? (separates touching/overlapping larvae)
  3. **Disease** — does this pixel belong to a Grasserie larva?
- **Per-larva post-processing** (`src/metrics.py::split_instances`): seeds = body − boundary → watershed back over the body → one region per larva → mean disease probability over the region decides **Healthy / Grasserie for that larva**. *(This describes the B1 pipeline. Since 30/10 the baseline is spatial embedding **without** watershed, see §3.5.)*
- **Joint loss**:
  $$\mathcal{L} = \lambda_{\text{body}}(\text{BCE}+\text{Dice}) + \lambda_{\text{bnd}}(\text{BCE}+\text{Dice}) + \lambda_{\text{dis}}\,\text{BCE}_{\text{inside body}}$$
  All terms skip **ignore regions** (`valid = 0`: real larvae without labels, tiny fragments); metrics do not count predictions there as errors.
- **Class convention**: `0 = Grasserie`, `1 = Healthy` (label files); in `masks_cls`: `0 = background`, `1 = Grasserie`, `2 = Healthy`.
- **Auxiliary tools**: **SAM 3** generates pseudo-masks from YOLO boxes. **Silkynet is no longer used** (multi-larva images without disease labels).
- **Legacy (deleted 2026-11-27)**: `experiments/multitask_vmunet_v1` / `multitask_swinunet` (binary mask + one disease label per image), `segfirst_*` and `models/swin_unet`. Their data folders no longer existed, so they could not run; the code stays in git history. Their old runs in `runs/` were deleted on 2026-11-27 (`runs/` is now only a scratch folder for `--smoke-test` runs, the `solov2` cache, and the default output when `--out-dir` is forgotten; real runs go to `Reports/Meeting_<date>/checkpoints/`).

---

## 🏗️ 2. Repository 4-Tier Architecture

Layout in [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md): `models/` (T1) → `src/` (T2) → `experiments/` (T3) → `runs/` (T4); `data/` and `runs/` are never committed.

### 🔒 Tier Rules
1. **`models/`** (`vmunet`, `sam3`, `silkynet`, plus `AdelaiDet` and `SpatialEmbeddings` as reference copies): upstream code. Do **not** modify; wrap backbones in `experiments/<exp>/model.py`.
2. **`src/`**: shared modules
   - [`src/dataset_instance.py`](src/dataset_instance.py): `InstanceSilkwormDataset` → `(image, body, boundary, disease, inst)`.
   - [`src/losses.py`](src/losses.py): `InstanceMultiTaskLoss` (+ legacy `SegLoss`, `ClsLoss`, `SegFirstMultiTaskLoss`).
   - [`src/metrics.py`](src/metrics.py): `split_instances`, `match_instances`, `summarize_instance_counts` (+ legacy Dice/accuracy helpers).
   - [`src/dataset_multitask.py`](src/dataset_multitask.py): legacy image-level dataset.
3. **`experiments/`**: each folder has `config.py`, `model.py`, `train.py`, `evaluate.py`, (`inference.py`), `notes.md`. Experiment-specific overrides use the fallback import pattern:
   ```python
   try:
       from .losses import CustomLoss
   except ImportError:
       from src.losses import CustomLoss
   ```
4. **Runs and results** (one place per meeting, never scatter them):
   - `Reports/Meeting_<date>/checkpoints/multitask_vmunet/<YYYY-MM-DD_HH-MM-SS>/`: `checkpoints/{best,last}.pth`, `logs/train_log.csv`, `config.yaml` (pass `--out-dir` to `train.py`; without it the run goes to `runs/multitask_vmunet/`).
   - From meeting 30/10 on, **one folder per model family** (`results/vmunet/`, `results/solov2/`), not per model: `scores/<model>/` = `eval_<split>.txt` + `run.yaml` (`run: <timestamp>`, `data: v3`, threshold used); `images/`, `images_dense/`, `data_test_photos/` = **one picture holds every model of the family** (Ảnh gốc | Ground truth | model A | model B | model C); plus `results/comparison/` for all models together (`mix_models/`) and the scripts (`source/`). Images carry only the panel names underneath. Older meetings use `results/<run>/eval_data_<data>/`; `utils/export_results_xlsx.py` reads all layouts. Analyses not tied to one run (SAM 3 checks, label audits) do not go in `results/`. `results/README.md` maps folder → model → run.
   - `<date>` is the date of the meeting where the work is presented (work done between two meetings goes into the later one).
5. **Results table** (`Reports/experiment_results.xlsx`, one file; tab "Kết quả" is the short view, tab "Chi tiết" has every metric for the thesis). **After every train + evaluation, update it**: save the scores as `eval_*.txt` in `results/<family>/scores/<model>/` (with `run.yaml`), run `python utils/export_results_xlsx.py` (fills the numbers, keeps the hand-written cells), then fill the new row's three manual columns: `Mã` (B0, B1, E1, …), `Đổi gì` (the **one** thing changed since the previous experiment: loss *or* architecture, never both) and `Ghi chú` (one line). Never edit the old rows' numbers by hand.

---

## 🛠️ 3. Essential Commands

> ⚠️ Always run scripts **as modules from the project root**: `python -m experiments.<exp>.<script>`.

### 3.0. School GPU server rules (Slurm) — binding for every AI assistant and developer

Placeholders `<USER>`, `<ACCOUNT>` and `<GATEWAY_IP>` stand for the real login, Slurm account and Gateway address, which are kept out of the repository on purpose (replace them when you run the commands).

Source: [`docs/GPU_Server_Slurm_Guide.md`](docs/GPU_Server_Slurm_Guide.md) (summary of the Khoa CNTT guide, with account and password removed). Never write the real password into any file, log, commit or message.

| Item | Value |
|---|---|
| Account / group | user `<USER>`, Slurm account `<ACCOUNT>`, QoS `normal` |
| Login machine | **Gateway** only (`<GATEWAY_IP>`); jobs run on `gpu01`, which Slurm assigns |
| Home (code, env, data, checkpoints, logs) | `/shared/users/<USER>` (private; never `chmod 777`) |
| Group quota (shared by **4 accounts**) | 16 CPU · 32 GB RAM · **1 A100-80GB at a time**; max **3 days per job**; max 4 running jobs per person |

**Hard rules**
1. **Nothing heavy runs on the Gateway** (training, evaluation over a whole split, SAM 3 labelling, dense-photo figures, dataset builds). Everything CPU/GPU-heavy goes through `srun` (short tests) or `sbatch` (long jobs). Do not SSH into `gpu01` to run training.
2. **`tmux` is not a substitute for Slurm for GPU work.** It is only for `rsync`, downloads, environment installs and package builds on the Gateway. The group has one GPU, so run sets of experiments as separate `sbatch` jobs one after another (`utils/launch_mix_runs.sh` does this for the five mixed-data runs).
3. **Always pass `--time`** (≤ `3-00:00:00`) and `--gres=gpu:a100:1` when a GPU is needed. Request CPU/RAM close to the real need so the other three members are not blocked.
4. **Checkpoint and resume**: save checkpoints (with optimizer state) periodically; **test `--resume` before a long job**; a job over 3 days is killed, so split training and resume it in a new job. This repo already writes `last.pth` + `--resume`.
5. Keep logs, checkpoints and outputs under `/shared/users/<USER>`; delete temporary data and old checkpoints that are no longer needed.
6. Never share the account or password, never `chmod/chgrp/chown` things you do not manage. On `Permission denied`, stop and ask the admin.

**Resources by task**

| Task | CPU | RAM | GPU |
|---|---|---|---|
| Code check, smoke test without GPU | 2 | 2–4G | 0 |
| GPU debug / `--smoke-test` | 2–4 | 4–8G | 1 |
| Normal training | 4–8 | 8–16G | 1 |
| Group maximum | 16 | 32G | 1 |

**Commands**
```bash
squeue -u <USER>          # my jobs          | squeue -A <ACCOUNT>   # who holds the group's GPU
sacct -u <USER> --starttime today             # history
tail -f logs/<name>-<JOBID>.out                  # follow a log
scancel <JOBID>                                  # cancel
# smoke test on the GPU (15 min slot), via the project template:
SMOKE=1 TRAIN_ARGS="--arch branch --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=smoke_branch --time=00:15:00 --cpus-per-task=4 --mem=8G
```
A job whose reason is `AssocGrpGRES` (state `PD`) is waiting because another group member holds the GPU; it starts by itself.

**Project template: [`utils/slurm/train.sbatch`](utils/slurm/train.sbatch) + [`utils/slurm/submit.sh`](utils/slurm/submit.sh)** (the sbatch file documents every variable at its top). `submit.sh` creates `logs/` first (Slurm does **not** create it, and the job would die without a log) and passes options through to `sbatch`; parameters travel as environment variables (`--export` cannot carry a value that contains commas).

| Variable | Meaning | Default |
|---|---|---|
| `OUT_DIR` | folder that holds the runs (required unless `SMOKE=1`) | – |
| `TRAIN_ARGS` | arguments of `train.py`, e.g. `"--arch branch --seed 42 --train-mix v3:1 dense_v2:8"` | empty |
| `MODULE` | training module | `experiments.multitask_vmunet_arch.train` |
| `RESUME` | empty = new run · `auto` = newest run in `OUT_DIR` · or a run folder / `last.pth` | empty |
| `SMOKE` | `1` = only `--smoke-test` (5 train + 3 val batches), writes nothing to `OUT_DIR` | empty |
| `PY` | Python of the environment, always called by full path (no `activate`) | `<project>/../envs/silk/bin/python` (the env next to the project folder) |

**Scoring / figures also need the GPU** (Mamba kernel): [`utils/slurm/eval.sbatch`](utils/slurm/eval.sbatch) runs a bash script (`SBATCH_FILE=utils/slurm/eval.sbatch SCRIPT=<file> bash utils/slurm/submit.sh --job-name=eval_x --time=04:00:00 [--dependency=afterok:<train job>]`); example: `Reports/Meeting_2026-11-27/results/comparison/source/run_after_train.sh` (scores `deep3_tf`/`attn_tf` then draws images incl. the 2 `data/test` photos).

Defaults inside the file (no `--account` line: your default Slurm account is used; pass `--account=<ACCOUNT>` to `submit.sh` to override): `--partition=cpu --gres=gpu:a100:1 --cpus-per-task=6 --mem=16G --time=12:00:00`, logs in `logs/<job-name>-<jobid>.out/.err`; any `sbatch` option given to `submit.sh` (e.g. `--time=1-12:00:00`) overrides them. The script prints host, GPU and torch version, **stops if CUDA is not available**, passes `--gpu 0` itself and stops with a clear message if the env's Python does not exist.

```bash
# full training of one architecture variant (the user submits it)
OUT_DIR=Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch \
TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=arch_branch --time=12:00:00
# the job was stopped (time limit, reboot): continue the same run, TRAIN_ARGS unchanged (--arch / --train-mix / --data-root must be repeated)
RESUME=auto OUT_DIR=<same> TRAIN_ARGS="<same>" bash utils/slurm/submit.sh --job-name=arch_branch_r2 --time=12:00:00
```
Test `RESUME` once on a short run before a long job (checklist below). `utils/launch_mix_runs.sh` uses the same template to queue the five mixed-data runs one after another (`--dependency=afterany`).

**Pre-run checklist**: on the Gateway · code/data under `/shared/users/<USER>` · env activated · one small batch tested (`--smoke-test`) · `--time` set (≤ 3 days) · CPU/RAM just enough · `--gres=gpu:a100:1` if a GPU is needed · checkpoint/resume configured · log location known.

**For Claude**: write code and run only light checks (imports, shape tests via `srun` with 0 GPU or a short GPU slot). Prepare the `sbatch` file and the exact command; the user submits full training/evaluation. Never launch long jobs, `tmux` GPU runs or heavy scripts on the Gateway.

### 3.1. Environment
```bash
# Environment "silk" lives in /shared/users/<USER>/user_NVTT/envs/silk. In srun/sbatch call its Python by FULL PATH (no activate):
/shared/users/<USER>/user_NVTT/envs/silk/bin/python -m experiments.multitask_vmunet_arch.train ...
# Python 3.12, torch 2.4.1 + CUDA 12.4, mamba_ssm 2.2.2 (fast selective_scan kernel)
```
- Setup (`pip install`, wheel download) is light and may be done on the Gateway; building `mamba_ssm`/detectron2 and anything that takes real CPU time goes through `srun`. The environment is **`/shared/users/<USER>/user_NVTT/envs/silk`** (Python at the full path above): call that Python directly in every `srun`/`sbatch` command instead of `activate`; `utils/slurm/train.sbatch` does this (override with `PY=`). Older notes that say `source .venv/bin/activate` mean this env now.
- VM-UNet needs the CUDA `selective_scan` kernel from `mamba_ssm`. Without it `vmamba.py` falls back to a pure-PyTorch loop: ~18 s per step instead of ~0.1 s (batch 8, 256²). At startup you must see `[VMAMBA] Fast C++ CUDA selective_scan_fn loaded successfully!`.
- **No pretrained weights are loaded.** `pretrained_path` in every config points to `models/vmunet/pre_trained_weights/vmamba_small_e238_ema.pth`, but that folder holds only a README, so `load_pretrained` prints "Không có pretrained → train từ đầu" and every run (baseline included) trains from scratch. The published VM-UNet uses ImageNet-pretrained VMamba weights; adding them would be an initialisation change, not an architecture change.
- torch is pinned to 2.4.1 because prebuilt `mamba_ssm` wheels only exist up to torch 2.4 (the server's `nvcc` 11.3 cannot build it for newer CUDA). Install steps: see README.
- detectron2 (for `experiments/solov2`, AdelaiDet's SOLOv2) is installed in the same env, built with `CUDA_HOME=/usr/local/cuda-12.6` (the `nvcc` 11.3 on PATH is too old); AdelaiDet's own CUDA ops are not built (see `experiments/solov2/adet_shim.py`).

### 3.2. Data
```bash
# SAM 3 pseudo-masks from YOLO boxes
python utils/sam3_label_from_yolo.py --input-yaml data/raw/silkworm_yolo_bbox/data.yaml --output-dir <out> --prompt silkworm --no-box-fallback --device cuda

# Augmented per-larva dataset (one call per split; sources never cross splits). Full pipeline for the current data:
python utils/build_sam3_seg_v2/fix_seg_v3.py train valid test   # fix SAM 3 masks from the rescan → data/sam3_seg_v3
bash utils/build_sam3_seg_v2/build_aug20k_v3.sh                 # → data/sam3_aug20k_v3
# (the rescan itself, utils/sam3_scan_dets.py, the rescan and `sam3_seg_v2` were deleted on 2026-11-27, so `fix_seg_v3.py` cannot run now; `build_aug20k_v3.sh` still can, from `data/sam3_seg_v3`)
```

### 3.3. Train / evaluate (primary experiment)
```bash
python -m experiments.multitask_vmunet.train --smoke-test --gpu 0     # 5 train + 3 val batches (inside srun/sbatch, §3.0)
python -m experiments.multitask_vmunet.train --gpu 0 --out-dir Reports/Meeting_<date>/checkpoints/multitask_vmunet [--batch-size 4] [--epochs 40] [--data-root <dir>]
python -m experiments.multitask_vmunet.evaluate --checkpoint <run>/checkpoints/best.pth --split test
python -m experiments.multitask_vmunet.evaluate --checkpoint ... --split test_real [--data-root <dir>]
```
- The default `data_root` (config.py) is `data/sam3_aug20k_v3`. Old runs trained on deleted data cannot be re-scored (see §5); **always record which data a score was measured on.**
- **Dense-photo check (mandatory for every new model/run):** the two photos in `data/test/` (`image.png`, `image copy.png`: many larvae on green leaves, no labels, out of the training domain) must always be run and shown, because handling a photo with very many larvae is a goal of the project (Limitation 2). Update the checkpoint paths in `Reports/Meeting_2026-10-30/results/comparison/source/dense_photos.py` for the new run and run `PYTHONPATH=. python .../dense_photos.py --gpu <n>` (output: `comparison/dense_photos/*.png` + `counts.md`; for the mix-trained models `make_figures_watershed_mix.py` and `make_figures_mix.py` already write `vmunet/data_test_photos/` and `solov2/data_test_photos/`). Report the body-channel probability too: if it is ≈ 0 the model does not see the larvae at all (domain gap), not a post-processing problem. Status on 2026-10-28: B1, Disc and SpatialEmb find 0–2 larvae on these photos (body max prob ≈ 0.0–0.07 for B1).
- With `--resume` pass `--data-root` again; the run folder is the one given to `--resume`.
- **Every command in this section runs inside `srun`/`sbatch`, not on the Gateway** (§3.0). Train with `sbatch` (it survives closing the terminal; `--time` ≤ 3 days, then `--resume` in a new job). Do **not** use `tmux` for GPU training. The GPU index is `--gpu 0` because Slurm exposes only the granted GPU.

- **Mixed data** (v3 + `dense_seg_v2`, disease loss off for the dense photos): VM-UNet scripts `multitask_vmunet_spatialemb/spatialonly` take `--train-mix v3:1 dense_v2:8` (`src/dataset_instance.py::MixedScaleCropDataset`, sources in `MIX_SOURCES`); SOLOv2 (`experiments/solov2`, variants `r50` / `mamba` / `vmunet`) takes `--train-sets v3:train dense_v2:train*8`. `utils/launch_mix_runs.sh` queues the five runs as chained `sbatch` jobs (`bash utils/launch_mix_runs.sh [names]`, `DRY=1` prints the commands, `CK=` sets the checkpoint folder); the original runs of 2026-10-28 used `tmux` on a 2-GPU server, which the school server no longer allows.
- **Architecture variants** (same loss, data and training as the baseline; only `--arch` and `--seed` differ):

  ```bash
  python -m experiments.multitask_vmunet_arch.test_arch                                   # shape / parameter check of every arch
  python -m experiments.multitask_vmunet_arch.train --gpu 0 --arch branch --seed 42 --train-mix v3:1 dense_v2:8 \
      --out-dir Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch           # arch: base | deep3 | branch | attn | x0skip | deep3_tf | attn_tf
  ```

### 3.4. Metrics in `train_log.csv`
| Column | Meaning |
|---|---|
| `body_dice` | pixel Dice of the body channel |
| `inst_f1` | larvae correctly separated (IoU ≥ 0.5), regardless of disease |
| `cls_acc_matched` | among correctly separated larvae, fraction with the correct diagnosis |
| `e2e_f1` | separated **and** correctly diagnosed — **main score**, used to pick `best.pth` |
| `grasserie_recall` | fraction of diseased larvae found and flagged (missing a sick larva is the costly error) |

Objects smaller than `min_area` (100 px at 256²) are ignored on both sides (SAM 3 noise, slivers hidden by leaves).

⚠️ **Counting convention**: one larva = one id, even when a leaf hides it into several pieces. `split_instances` outputs one region per connected piece, so on composed images `inst_f1` is capped near **0.79** even for perfect maps (0.99 if each piece counted as a larva). Do not read the low precision on `valid`/`test` (≈0.66) as the model missing larvae: most of it is pieces of one larva counted as several. Details in `docs/DATASET_STRUCTURE.md` §2.5.

### 3.5. Where the current decisions and results live (read these before working)

The advisor's decisions, the action items and the latest measurements change every meeting, so they are **not copied here** (copies drift). Before any task:
1. Read the newest `meetings/<date>.md`: the advisor's decisions and action items. It overrides every older note.
2. Read the newest `Reports/Meeting_<date>/meeting_preparation.md`: what was measured since, with numbers and open questions for the advisor.
3. Older minutes (`meetings/*.md`) only for history or when the latest one points to them.

Standing conventions (stable; they do not depend on one meeting):
- **Instance method**: spatial embedding (Neven 2019); larvae are separated by clustering around seeds (`cluster_spatial_embeddings`), **no watershed**. `split_instances` and the boundary channel stay in the code only to reproduce B1 / E1 / E2 (older reports); "with vs without watershed on the same E2" is an ablation.
- **Official baseline**: **VM-UNet + Spatial (train v3 + ảnh dày)** = `spatialonly_mix` (body + disease + offset/σ/seed channels, no boundary channel). Architecture variants live in `experiments/multitask_vmunet_arch` (`--arch base|deep3|branch|attn|x0skip|deep3_tf|attn_tf`); the loss, data and training stay the baseline's.
- **Model names** in reports and figures are descriptive, not E1/E2/E3: **VM-UNet + Watershed** (B1), **VM-UNet + Discriminative** (E1), **VM-UNet + Spatial + biên** (E2), **VM-UNet + Spatial** (E3), plus the training data ("train v3" or "train v3 + ảnh dày"). Folder and `run.yaml` names stay unchanged (the Excel keys on them). In test figures the answer panel is always named **Ground truth**.
- **Counting**: one larva = one id even when a leaf hides it into several pieces (§3.4); the per-piece number is only a supplement. This convention is what makes watershed score lower; defend it by the task (one diagnosis per larva), not by saying watershed is worse in absolute terms.
- **One change at a time**, everything logged (version, config, epoch). A difference between one-seed runs smaller than the seed noise of the baseline (3 seeds, see the latest `meeting_preparation.md`) is not a result.
- **"Centre" larva** = whole body visible (does not touch the image border); evaluate centre larvae first and also report all larvae.
- Labels are SAM 3 pseudo-masks; the ground truth of the dense photos in `data/test` is SAM 3 as well, so it only compares models with each other.

---

## 🎓 4. Mentor Instructions for AI Assistant

> 💡 The user is an undergraduate student learning deep learning and multi-task learning. Act as a **patient, encouraging, expert research mentor**.

1. **Explain the "why"** — e.g. why Dice is added for the sparse boundary channel, why the disease loss is computed only inside the body, why watershed needs seeds.
2. **Workflow**: verify existing code before changing it → break work into steps (data → model → training → evaluation) → verify by running code → teach how to read `train_log.csv`.
3. **Common scenarios**:
   - **Loss imbalance**: if `inst_f1` stalls while the disease loss drops, raise `lambda_boundary`; if diagnosis lags, raise `lambda_disease`.
   - **Touching larvae merged**: check the boundary channel and `boundary_thr`; a thicker `boundary_width` separates more but may split thin larvae.
   - **OOM / slow training**: confirm the fast kernel is loaded first (≈0.1 s/step at batch 8; 40 epochs ≈ 3 h); then lower `--batch-size` or keep `amp=True`. The group shares one A100 through Slurm — check `squeue -A <ACCOUNT>` to see who holds it, and `nvidia-smi` inside your job.
   - **Import errors**: run with `python -m ...` from the project root.

---

## 📊 5. Datasets

See [`docs/DATASET_STRUCTURE.md`](docs/DATASET_STRUCTURE.md).
- `data/raw/` — original downloaded data, read-only: `silkworm_yolo_bbox` (images + boxes + disease class; was `yolo_bbox`), `dense_photos_fl_coco` (Roboflow "fl"), `silkworm_extra_yolo` (second Roboflow set, unused), `silkynet/` (`labelme_frames`, `release_train`, `release_test`).
- `data/sam3_seg_v3` — SAM 3 masks of the `silkworm_yolo_bbox` images after the rescan fix; the source of `sam3_aug20k_v3`.
- `data/sam3_aug20k_v3` — **primary**: per-larva maps (`masks_inst`, `masks_cls`, `masks_ignore`); `train` 19,989 (6,872 real + 13,117 composed; 11 damaged composed images removed on 2026-10-17, see DATASET_STRUCTURE §2.5) / `valid` 1,000 / `test` 1,000 (composed) and `valid_real` 505 / `test_real` 499 (real photos). Built from `sam3_seg_v3`: scene-based split (old Roboflow split leaked ~80% of valid/test), SAM 3 masks fixed by a thorough rescan (bad masks removed, missing larvae added or put in `masks_ignore/`).
- `data/dense_seg_v2` — **dense multi-larva photos** with per-larva masks and **no disease label** (`raw/dense_photos_fl_coco` CC BY 4.0 + `raw/silkynet`; 563 train / 40 valid / 20 test; 12,326 larvae). = `dense_seg_v1` (original polygons, which miss many larvae; deleted 2026-11-27) + larvae added by a SAM 3 scan (score ≥ 0.7 → label, 0.5–0.7 → ignore; `utils/build_dense_seg/apply_sam3_missing.py`). Disease class is `3 = unknown`: dataset returns `disease = -1`, the disease loss skips it and scoring never counts a diagnosis there as wrong (`e2e_f1 = inst_f1`). For Limitation 2; see DATASET_STRUCTURE §2.7. Larvae SAM 3 scores < 0.5 are still unlabelled.
- **Cleanup 2026-11-27**: `data/legacy/` was deleted (mixes and intermediate folders: `sam3_aug20k`, `sam3_aug20k_v1`, `mixed_10k`, `sam3_seg`, `sam3_seg_v2`, `sam3_scan*`, `dense_seg_v1`, ...). Old runs `2026-10-03_23-12-56` and `2026-10-14_00-01-58` can no longer be re-scored (their saved scores stay). Scripts that rebuild data from the deleted folders cannot run until the inputs are recreated; list in `docs/DATASET_STRUCTURE.md` §1.
- `data/test` — 2 dense real photos with no labels (out of the training domain, mandatory visual check, §3.3). `data/test/sam3_gt` = SAM 3 pseudo-labels of those two photos (46 and 29 larvae; `summary.md`), used to compare models with each other, not as true ground truth.
- Labels are SAM 3 pseudo-masks and class-from-filename; they have not been checked by an expert.

Rules: split by **scene**, never by image (near-identical shots of one larva stay together); raw data is read-only; paths in code are relative to the project root; `images/<stem>` ↔ `masks*/<stem>.png` ↔ `labels/<stem>.txt`.

---

## 💻 6. Coding Standards

- Python 3.12, PyTorch ≥ 2.0; explicit type hints on all functions.
- Hyperparameters live in dataclasses in `experiments/<exp>/config.py`; each run saves a `config.yaml` snapshot.
- Device: `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- Reproducibility: set `random`, `np.random`, `torch.manual_seed(cfg.seed)` at the start of training.
- Commit messages: short, no co-author trailer.

---

## 🔍 7. Quick Reference

| Task | File |
|---|---|
| Data generation | [`utils/augment_mixed_10k.py`](utils/augment_mixed_10k.py), [`utils/build_sam3_seg_v2/`](utils/build_sam3_seg_v2/) |
| Run outputs | `Reports/Meeting_<date>/checkpoints/multitask_vmunet/<timestamp>/` |
| Results of a model | `Reports/Meeting_<date>/results/<family>/{scores/<model>,images,images_dense,data_test_photos}/` (`vmunet/`, `solov2/`), all models together in `results/comparison/` (see `results/README.md`) |
| Advisor decisions and action items | newest `meetings/<date>.md` (see §3.5); the learning plan is `docs/learning_roadmap.md` |
| Current limitations of the baseline | `Reports/Meeting_2026-10-17/results/limitations_summary.md` |
| Content for the next advisor meeting | `Reports/Meeting_<date>/meeting_preparation.md` (Vietnamese; made with the project skill `.claude/skills/meeting-preparation`); minutes in `meetings/<date>.md` |
| Submit a job on the school server | `utils/slurm/submit.sh` + `utils/slurm/train.sbatch` (§3.0); rules: `docs/GPU_Server_Slurm_Guide.md` |
| Results table | `Reports/experiment_results.xlsx` (was `ketqua_thi_nghiem.xlsx` until 2026-10-28) |
