# Silkworm Per-Larva Segmentation & Disease Detection

Given a photo of silkworm larvae on a production line, the system **segments every larva individually, even when larvae touch or overlap, and diagnoses each one as Healthy or Grasserie**.

## Approach

- **VM-UNet (Visual Mamba) + spatial embeddings** (Neven et al., 2019): one encoder–decoder with per-pixel outputs: **body**, **disease**, and **offset, σ, seed** (every pixel points to the centre of its own larva, so the pieces of one larva hidden by a leaf agree on one centre).
- **Post-processing:** pixels are clustered around seeds (`cluster_spatial_embeddings`, no watershed) → one region per larva → mean disease probability = diagnosis. One larva = one id, even when a leaf hides it into several pieces.
- **Loss:** body (BCE + Dice) + disease (BCE inside the body only) + spatial-embedding loss; ignore regions carry no loss.
- **Data:** SAM 3 turns YOLO boxes into masks; a composition pipeline builds scenes with overlapping larvae, leaf occlusion and photometric changes; real dense photos (no disease label) are mixed in during training.
- **Metrics per larva:** separation F1 (IoU ≥ 0.5), diagnosis accuracy, end-to-end F1 `e2e_f1` (main score), Grasserie recall.
- **Current research:** architecture variants of the baseline in `experiments/multitask_vmunet_arch` (separate decoder, deeper stage, global attention, transformer blocks) for **overlap and occlusion**, with computation cost reported. Decisions per meeting: newest file in [`meetings/`](meetings/).

## Layout

```text
models/       upstream code (vmunet, sam3, silkynet; do not edit)
src/          shared code: dataset_instance.py, losses.py, metrics.py
experiments/  multitask_vmunet_spatialonly (baseline), multitask_vmunet_arch (variants), multitask_vmunet / _disc / _spatialemb (older), solov2 (reference)
utils/        data building, SAM 3 tools, results export, slurm/ (train.sbatch, eval.sbatch, submit.sh)
data/         (not committed) sam3_aug20k_v3, dense_seg_v2, sam3_seg_v3, test_real (2 dense photos), raw/
Reports/      (not committed) one folder per meeting: checkpoints + results + meeting_preparation.md
meetings/     advisor minutes: decisions and action items
```
See `CLAUDE.md` for conventions and the school-server rules.

## Installation

VM-UNet needs the CUDA `selective_scan` kernel from `mamba_ssm` (~0.1 s/step instead of ~18 s); prebuilt wheels exist only up to torch 2.4.
```bash
python3.12 -m venv .venv && source .venv/bin/activate     # on the school server: use the shared env and call its bin/python by full path
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install --no-deps "https://github.com/state-spaces/mamba/releases/download/v2.2.2/mamba_ssm-2.2.2+cu122torch2.4cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
pip install -r requirements.txt
```

## Running on the school GPU server (Slurm)

One A100-80GB shared by the whole group, jobs ≤ 3 days. SSH only to the Gateway; **everything heavy goes through Slurm** (never train on the Gateway, no `tmux` for GPU work, always `--time`). Details: `CLAUDE.md` §3.0.
```bash
# from the project root, on the Gateway
SMOKE=1 TRAIN_ARGS="--arch branch --train-mix v3:1 dense_v2:8" bash utils/slurm/submit.sh --job-name=smoke --time=00:15:00 --cpus-per-task=4 --mem=8G
OUT_DIR=Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=arch_branch --time=12:00:00
RESUME=auto OUT_DIR=<same> TRAIN_ARGS="<same>" bash utils/slurm/submit.sh --job-name=arch_branch_r2 --time=12:00:00   # continue after a stop
squeue -u $USER ; tail -f logs/<job-name>-<jobid>.out ; scancel <jobid>
```
Inside a job the GPU index is `--gpu 0`.

## Quick start (inside a Slurm job)

```bash
python -m experiments.multitask_vmunet_spatialonly.train --smoke-test --gpu 0
python -m experiments.multitask_vmunet_arch.train --gpu 0 --arch deep3 --seed 42 --train-mix v3:1 dense_v2:8 --out-dir Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_deep3
python -m experiments.multitask_vmunet_arch.evaluate --checkpoint <run>/checkpoints/best.pth --split test_real
```
`--arch`: `base | deep3 | branch | attn | x0skip | deep3_tf | attn_tf | deep3_skipattn | deep3_skipx | deep3_skipxattn | deep3_tf_skipattn | deep3_tf_skipx | deep3_tf_skipxattn | deep3_skipaddx`. Save scores as `Reports/Meeting_<date>/results/<family>/scores/<model>/eval_<split>.txt` (+ `run.yaml`), then `python utils/export_results_xlsx.py`.
