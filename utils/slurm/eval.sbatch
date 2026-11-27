#!/bin/bash
# Template Slurm để CHẤM ĐIỂM / vẽ ảnh (cần GPU vì kernel selective_scan của Mamba): chạy một script bash trên GPU được cấp.
# Quy định server: CLAUDE.md §3.0. Dùng qua utils/slurm/submit.sh với SBATCH_FILE (tự tạo logs/):
#   SBATCH_FILE=utils/slurm/eval.sbatch SCRIPT=Reports/Meeting_2026-11-27/results/comparison/source/run_after_train.sh \
#     bash utils/slurm/submit.sh --job-name=eval_tf --time=04:00:00 --dependency=afterany:<JOBID train>
# Trong SCRIPT: dùng "$PY" cho Python và luôn --gpu 0; PYTHONPATH đã đặt sẵn là thư mục gốc dự án.

#SBATCH --job-name=eval
#SBATCH --partition=cpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00               # BẮT BUỘC khai báo; tối đa 3-00:00:00
#SBATCH --output=logs/%x-%j.out          # relative to the submit dir; utils/slurm/submit.sh cd's to the project root first
#SBATCH --error=logs/%x-%j.err

set -eo pipefail
PROJECT="${SLURM_SUBMIT_DIR:-$PWD}"   # project root: submit through utils/slurm/submit.sh
export PY="${PY:-$PROJECT/../envs/silk/bin/python}"
cd "$PROJECT"
export PYTHONPATH="$PROJECT"
echo "=== $(date '+%F %T') | HOST=$(hostname) JOB=$SLURM_JOB_ID NAME=$SLURM_JOB_NAME CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
if [ ! -x "$PY" ]; then echo "LỖI: không thấy Python: $PY" >&2; exit 2; fi
if [ -z "${SCRIPT:-}" ] || [ ! -f "$SCRIPT" ]; then echo "LỖI: SCRIPT chưa đặt hoặc không tồn tại: ${SCRIPT:-}" >&2; exit 2; fi
export PATH="$(dirname "$PY"):$PATH"
bash "$SCRIPT"
echo "=== $(date '+%F %T') | xong job $SLURM_JOB_ID"
