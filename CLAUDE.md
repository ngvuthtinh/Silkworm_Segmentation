# CLAUDE.md — Silkworm Per-Larva Segmentation & Disease Detection

Guidance for AI assistants and developers. Talk to the user in **Vietnamese**; code, docs and commit messages in English; meeting reports in Vietnamese. The user is an undergraduate student: act as a patient research mentor (explain the "why", verify existing code before changing it, run code to check, teach how to read `train_log.csv`).

## 1. Goal and model

- **Use case:** silkworm production line. For every photo: **find each larva individually**, even when larvae touch or overlap, and **diagnose each as Healthy or Grasserie**. Current research focus: **overlap and occlusion**.
- **Model:** VM-UNet (Visual Mamba) + **spatial embedding** (Neven 2019), one encoder–decoder with 7 output maps: body, disease, offset (x, y), σ ×2, seed. Larvae are separated by clustering around seeds (`src/metrics.py::cluster_spatial_embeddings`), **no watershed**; the mean disease probability of a region is that larva's diagnosis.
- **Loss:** body (BCE + Dice) + disease (BCE inside the body only, skipped where the disease is unknown) + spatial-embedding loss. Ignore regions (`valid = 0`) carry no loss and no score.
- **Class convention:** label files `0 = Grasserie, 1 = Healthy`; `masks_cls`: `0 = background, 1 = Grasserie, 2 = Healthy, 3 = unknown disease`.
- **Older pipelines** (B1: body + boundary + disease with watershed, E1, E2) stay in the code only to reproduce older reports and as ablations. The legacy experiments `multitask_vmunet_v1`, `multitask_swinunet`, `segfirst_*` and `models/swin_unet` were deleted on 2026-11-27 (code is in git history).
- **Tools:** SAM 3 makes pseudo-masks from YOLO boxes. Silkynet is only a source of the dense photos.

## 2. Repository rules

Tiers: `models/` (upstream, **do not edit**; wrap in `experiments/<exp>/model.py`) → `src/` (shared: `dataset_instance.py`, `losses.py`, `metrics.py`) → `experiments/` (one folder per experiment: `config.py`, `model.py`, `train.py`, `evaluate.py`, `inference.py`, `notes.md`) → `Reports/` (runs and results). `data/`, `Reports/`, `runs/`, `logs/` and `docs/` are not committed. `docs/` holds local notes (`PROJECT_STRUCTURE.md`, `DATASET_STRUCTURE.md`, `GPU_Server_Slurm_Guide.md`, `learning_roadmap.md`).

- A new experiment is a **copy** of the nearest folder, so code behind a reported run is never touched. Experiment-specific overrides: `try: from .losses import X  except ImportError: from src.losses import X`.
- **Runs and results live in one place per meeting:** `Reports/Meeting_<date>/checkpoints/<experiment>/<timestamp>/` (`checkpoints/{best,last}.pth`, `logs/train_log.csv`, `config.yaml`; always pass `--out-dir`) and `Reports/Meeting_<date>/results/<family>/{scores/<model>,images,images_dense,data_test_photos,csv}/` (`vmunet/`, `solov2/`; **one picture holds every model of the family**: Ảnh gốc | Ground truth | model A | model B ...), `results/comparison/` for all models together and the scripts in `source/`. `<date>` is the meeting where the work is presented. `runs/` is only scratch (smoke tests, `solov2` cache, default output if `--out-dir` is forgotten).
- **Results table** `Reports/experiment_results.xlsx`: after every train + evaluation save `eval_*.txt` + `run.yaml` in `scores/<model>/`, run `python utils/export_results_xlsx.py` (keeps hand-written cells), then fill the new row's `Mã`, `Đổi gì` (the **one** thing changed since the previous experiment) and `Ghi chú`. Never edit old numbers by hand.
- **Before any task read:** (1) the newest `meetings/<date>.md` (decisions and action items; overrides older notes), (2) the newest `Reports/Meeting_<date>/meeting_preparation.md`. These are not copied here, to avoid drift.

## 3. School GPU server (Slurm) — binding for every assistant and developer

Placeholders `<USER>`, `<ACCOUNT>`, `<GATEWAY_IP>` stand for the real login, Slurm account and Gateway address, **kept out of the repository on purpose; never write real values, a password or a token into any tracked file, log, commit or message.** Full guide: `docs/GPU_Server_Slurm_Guide.md`.

| Item | Value |
|---|---|
| Access | SSH to the **Gateway** only; jobs run on `gpu01`, assigned by Slurm. Home `/shared/users/<USER>` (private; never `chmod 777`) |
| Group quota (shared by **4 accounts**) | 16 CPU · 32 GB RAM · **1 A100-80GB at a time**; ≤ 3 days per job; ≤ 4 running jobs per person |

**Hard rules**
1. **Nothing heavy on the Gateway** (training, scoring a split, SAM 3, figures, dataset builds): use `srun` (short tests) or `sbatch`. No SSH to `gpu01` to run training.
2. **`tmux` is not a substitute for Slurm** for GPU work (only for downloads, installs, builds on the Gateway). One GPU for the group: run experiment sets as chained `sbatch` jobs (`utils/launch_mix_runs.sh`).
3. **Always `--time`** (≤ `3-00:00:00`) and `--gres=gpu:a100:1` for a GPU job. Request CPU/RAM close to real use; **measured: training ≈ 3 GB RAM, scoring ≈ 2 GB, so ask `--mem=6G` (train) / `4G` (eval)**, 4–6 CPUs. VRAM (80 GB) is a different resource from RAM (32 GB, shared by the group).
4. Save checkpoints (with optimizer) and **test `--resume` before a long job** (`last.pth` + `--resume`; a job over 3 days is killed).
5. Keep outputs under `/shared/users/<USER>`; delete temporary data and old checkpoints. Never share the account, never `chmod/chgrp/chown` what you do not manage; on `Permission denied` stop and ask the admin.

```bash
squeue -u <USER>   ;   squeue -A <ACCOUNT>        # my jobs / who holds the group's GPU (PD + AssocGrpGRES = waiting for it)
sacct -j <JOBID> --format=JobID,Elapsed,ReqMem,MaxRSS,State   # real time and RAM used, to tune the next request
tail -f logs/<name>-<JOBID>.out ; scancel <JOBID>
```

**Templates** (`utils/slurm/`): `submit.sh` creates `logs/` (Slurm does not; the job would die without a log), cd's to the project root and passes options to `sbatch`; parameters travel as environment variables.

| Variable | Meaning |
|---|---|
| `OUT_DIR` | folder holding the runs (required unless `SMOKE=1`) |
| `TRAIN_ARGS` | arguments of `train.py`, e.g. `"--arch deep3_tf --seed 42 --train-mix v3:1 dense_v2:8"` |
| `MODULE` | training module, default `experiments.multitask_vmunet_arch.train` |
| `RESUME` | empty = new run · `auto` = newest run in `OUT_DIR` · or a run folder |
| `SMOKE` | `1` = only `--smoke-test` (5 train + 3 val batches) |
| `PY` | env Python called by full path (no `activate`); default `<project>/../envs/silk/bin/python` |
| `SBATCH_FILE`, `SCRIPT` | `SBATCH_FILE=utils/slurm/eval.sbatch SCRIPT=<bash script>` runs scoring/figures on the GPU (also needs the Mamba kernel) |

```bash
SMOKE=1 TRAIN_ARGS="--arch branch --train-mix v3:1 dense_v2:8" bash utils/slurm/submit.sh --job-name=smoke --time=00:15:00 --cpus-per-task=4 --mem=8G
OUT_DIR=Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=arch_branch --time=06:00:00 --mem=6G
RESUME=auto OUT_DIR=<same> TRAIN_ARGS="<same>" bash utils/slurm/submit.sh --job-name=arch_branch_r2 --time=06:00:00     # continue after a stop
SBATCH_FILE=utils/slurm/eval.sbatch SCRIPT=Reports/Meeting_2026-11-27/results/comparison/source/run_after_train.sh \
  bash utils/slurm/submit.sh --job-name=eval_tf --time=01:00:00 --mem=4G [--dependency=afterok:<train job>]               # score + figures
bash utils/slurm/progress.sh [-w]                                                                                          # progress of running jobs
```
Defaults in the file: default Slurm account (pass `--account=<ACCOUNT>` to override), `--partition=cpu --gres=gpu:a100:1 --cpus-per-task=6 --mem=16G --time=12:00:00`, logs in `logs/<name>-<jobid>.out/.err`. Inside a job the GPU index is `--gpu 0`. Scripts must be on the shared filesystem. A **full train** of an arch variant on the mixed data takes ≈ 4.5 h (≈ 6.6 min/epoch, 40 epochs); scoring all splits of one model ≈ 2 min.

**For Claude:** write code and run only light checks (imports, shapes, `srun` with 0 GPU or a short slot). Submit GPU jobs (`sbatch`) only when the user asks; never launch long jobs, `tmux` GPU runs or heavy scripts on the Gateway. Delete or overwrite data only after the user agrees.

## 4. Environment

Env `silk` = `/shared/users/<USER>/user_NVTT/envs/silk` (Python 3.12, torch 2.4.1 + CUDA 12.4, `mamba_ssm` 2.2.2 wheel, `opencv-python-headless`). In `srun`/`sbatch` call its Python **by full path**, never `activate`; run scripts as modules from the project root: `python -m experiments.<exp>.<script>`. Setup (`pip install`) is light and may be done on the Gateway; compiling goes through `srun`.
- VM-UNet needs the CUDA `selective_scan` kernel (log shows `[VMAMBA] Fast C++ CUDA selective_scan_fn loaded successfully!`); without it ~18 s/step instead of ~0.1 s. torch is pinned to 2.4.1 because prebuilt `mamba_ssm` wheels stop at 2.4.
- **No pretrained weights are loaded**: every run trains from scratch (`models/vmunet/pre_trained_weights/` holds only a README). Adding them would be an initialisation change, not an architecture change.
- Not installed: `fvcore`, `pycocotools`, `detectron2` (only `experiments/solov2` needs them) and the separate `sam3` conda env (SAM 3 scripts).

## 5. Data

Details in `docs/DATASET_STRUCTURE.md`. Paths are relative to the project root.
- `data/sam3_aug20k_v3` — **primary** per-larva set (`masks_inst`, `masks_cls`, `masks_ignore`): `train` 19,989 (6,872 real + 13,117 composed) / `valid` 1,000 / `test` 1,000 (composed) and `valid_real` 505 / `test_real` 499 (real photos). Built from `sam3_seg_v3` with a scene-based split (the old Roboflow split leaked ~80% of valid/test).
- `data/dense_seg_v2` — dense multi-larva photos, per-larva masks, **no disease label** (`masks_cls = 3` → `disease = -1`; on it `e2e_f1 = inst_f1`); 563 train / 40 valid / 20 test.
- `data/sam3_seg_v3` — SAM 3 masks of the raw YOLO images; source of `sam3_aug20k_v3`. `data/raw/` — original data, read-only: `silkworm_yolo_bbox`, `dense_photos_fl_coco`, `silkworm_extra_yolo`, `silkynet/`.
- `data/test_real` — 2 dense real photos, no labels (mandatory visual check, §6); `data/test_real/sam3_gt` = their SAM 3 pseudo-labels (46 and 29 larvae), used only to compare models with each other.
- Cleanup 2026-11-27: `data/legacy/` was deleted. Runs `2026-10-03_23-12-56` and `2026-10-14_00-01-58` cannot be re-scored (saved scores stay); `fix_seg_v3.py`, `apply_sam3_missing.py` and the other builders that read deleted folders cannot run; `build_aug20k_v3.sh` still rebuilds `sam3_aug20k_v3` from `sam3_seg_v3`.
- Rules: split by **scene**, never by image; raw data read-only; `images/<stem>` ↔ `masks*/<stem>.png` ↔ `labels/<stem>.txt`. Labels are SAM 3 pseudo-masks and class-from-filename, **not checked by an expert**.

## 6. Train, evaluate, report

```bash
python -m experiments.multitask_vmunet_arch.test_arch                      # shape / parameter check of every arch (light)
python -m experiments.multitask_vmunet_arch.train --gpu 0 --arch deep3_tf --seed 42 --train-mix v3:1 dense_v2:8 --out-dir Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_deep3_tf
python -m experiments.multitask_vmunet_arch.evaluate --checkpoint <run>/checkpoints/best.pth --split test_real [--data-root <dir>]
python -m experiments.multitask_vmunet_arch.measure_cost --gpu 0           # parameters, GMACs, ms/image, peak VRAM, train speed (needs the GPU free)
```
`--arch`: `base | deep3 | branch | attn | x0skip | deep3_tf | attn_tf | deep3_skipattn | deep3_skipx | deep3_skipxattn | deep3_tf_skipattn | deep3_tf_skipx | deep3_tf_skipxattn | deep3_skipaddx` (same loss, data, training; only `--arch` and `--seed` differ). Mixed data `--train-mix v3:1 dense_v2:8` (`MIX_SOURCES` in `src/dataset_instance.py`); SOLOv2 takes `--train-sets v3:train dense_v2:train*8`. With `--resume` pass `--data-root` and `TRAIN_ARGS` again. **Always record which data a score was measured on.** Every command here runs in `srun`/`sbatch`.

- **Dense-photo check (mandatory for every new model):** run and show the 2 photos of `data/test_real`, because photos with very many larvae are a goal of the project. Use `Reports/Meeting_2026-11-27/results/comparison/source/make_figures_tf.py --exp <models> --gpu 0` (writes `data_test_photos/`, the 18 standard images, the dense images and the CSV; see `run_after_train.sh`). Report the body-channel probability: ≈ 0 means the model does not see the larvae (domain gap), not a post-processing problem.
- **Figures show segmentation only** (advisor decision 27/11): the diagnosis of each larva goes to `results/vmunet/csv/diagnosis_per_larva.csv` and `diagnosis_per_image.csv`, not onto the picture. Diagnosis on dense photos is unreliable (no disease label at train).
- **Computation cost** (parameters, FLOPs, inference speed, GPU memory) must be reported for every variant against the baseline.

**Metrics in `train_log.csv`:** `body_dice` (pixel Dice of the body channel) · `inst_f1` (larvae separated, IoU ≥ 0.5) · `cls_acc_matched` (diagnosis accuracy among separated larvae) · `e2e_f1` (**main score**; separated **and** correctly diagnosed; picks `best.pth`) · `grasserie_recall` (missing a sick larva is the costly error). Objects under `min_area` (100 px at 256²) are ignored on both sides.

**Standing conventions**
- **Counting:** one larva = one id even when a leaf hides it into several pieces. `split_instances` returns one region per piece, so on composed data perfect maps reach `inst_f1` only ≈ 0.79 (0.99 if each piece counted); do not read the low precision on `valid`/`test` as missed larvae. Defend the convention by the task (one diagnosis per larva), not by saying watershed is worse in absolute terms.
- **Baseline:** `spatialonly_mix` = VM-UNet + Spatial (train v3 + dense photos). Model names in reports are descriptive: VM-UNet + Watershed (B1), + Discriminative (E1), + Spatial + biên (E2), + Spatial (E3). In figures the answer panel is named **Ground truth**; folder and `run.yaml` names stay unchanged (the Excel keys on them).
- **One change at a time**, everything logged (version, config, epoch). A difference between one-seed runs smaller than the baseline's seed noise (3 seeds, ±0.003 `e2e_f1`) is not a result.
- **"Centre" larva** = whole body visible (not touching the border): evaluate it first and also report all larvae.
- Common problems: loss imbalance (`inst_f1` stalls while the disease loss drops → raise the matching `lambda_*`); OOM or slow (check the fast kernel is loaded first; then lower `--batch-size`, keep `amp=True`); import errors (run with `python -m` from the project root).

## 7. Git and coding standards

- Python 3.12, PyTorch ≥ 2.0, type hints on all functions; hyperparameters in dataclasses in `experiments/<exp>/config.py` (each run saves `config.yaml`); `torch.device("cuda" if torch.cuda.is_available() else "cpu")`; seed `random`, `np.random`, `torch` from `cfg.seed`.
- Commit messages: short, no co-author trailer. Commit and push only when the user asks. Commit author is set per repository (`.git/config`). Pushing uses a repo-scoped **deploy key** (stored outside the repo, referenced by `core.sshCommand`); never ask for or store GitHub passwords/tokens on the shared server, and never put account names, the Slurm account, the Gateway address or other private data in tracked files (use the placeholders above).

## 8. Quick reference

| Task | Where |
|---|---|
| What to do next | newest `meetings/<date>.md`, then `Reports/Meeting_<date>/meeting_preparation.md` (Vietnamese; project skill `.claude/skills/meeting-preparation`) |
| Run outputs / model results | `Reports/Meeting_<date>/checkpoints/...` and `.../results/<family>/` (`results/README.md` maps folder → model → run) |
| Results table | `Reports/experiment_results.xlsx` via `utils/export_results_xlsx.py` |
| Submit / monitor jobs | `utils/slurm/` (§3) |
| Data details, structure, rules | `docs/DATASET_STRUCTURE.md`, `docs/PROJECT_STRUCTURE.md` |
| Baseline limitations | `Reports/Meeting_2026-10-17/results/limitations_summary.md` |
