#!/bin/bash
# Template Slurm cho mọi lần train của repo (mặc định: experiments/multitask_vmunet_arch).
# Quy định server: docs/GPU_Server_Slurm_Guide.md, tóm tắt ở CLAUDE.md §3.0.
#
# KHÔNG sbatch trực tiếp file này nếu chưa có thư mục logs/ (Slurm không tự tạo, job sẽ chết im lặng).
# Dùng utils/slurm/submit.sh (tự tạo logs/). Tham số truyền bằng biến môi trường (không dùng --export vì dấu phẩy):
#
#   biến        ý nghĩa                                                          mặc định
#   OUT_DIR     thư mục chứa các run (bắt buộc, trừ khi SMOKE=1)                  -
#   TRAIN_ARGS  tham số của train.py, vd "--arch branch --seed 42 --train-mix v3:1 dense_v2:8"   (rỗng)
#   MODULE      module train                                                      experiments.multitask_vmunet_arch.train
#   RESUME      rỗng = run mới | auto = run mới nhất trong OUT_DIR | <thư mục run / last.pth>   (rỗng)
#   SMOKE       1 = chỉ chạy --smoke-test (5 batch train + 3 batch val), không ghi vào OUT_DIR  (rỗng)
#   PY          Python của môi trường (gọi bằng đường dẫn đầy đủ, không activate)   <project>/../envs/silk/bin/python
#
# Ví dụ (từ thư mục gốc dự án, trên Gateway):
#   SMOKE=1 TRAIN_ARGS="--arch branch --train-mix v3:1 dense_v2:8" \
#     bash utils/slurm/submit.sh --job-name=smoke_branch --time=00:15:00 --cpus-per-task=4 --mem=8G
#   OUT_DIR=Reports/Meeting_<date>/checkpoints/multitask_vmunet_arch_branch \
#   TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
#     bash utils/slurm/submit.sh --job-name=arch_branch --time=12:00:00
#   # job bị dừng (hết --time, server khởi động lại...) → tiếp tục đúng run đó, TRAIN_ARGS giữ nguyên:
#   RESUME=auto OUT_DIR=<như trên> TRAIN_ARGS="<như trên>" bash utils/slurm/submit.sh --job-name=arch_branch_r2 --time=12:00:00
# Tham số dòng lệnh của submit.sh/sbatch (--time, --mem, ...) ghi đè các dòng #SBATCH bên dưới.

#SBATCH --job-name=train
#SBATCH --partition=cpu               # theo hướng dẫn của trường: partition "cpu", GPU xin bằng --gres
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6             # 4 dataloader worker (config.num_workers) + tiến trình chính
#SBATCH --mem=16G                     # train thường: 8–16G; cả nhóm tối đa 32G
#SBATCH --time=12:00:00               # BẮT BUỘC khai báo; tối đa 3-00:00:00. Ước lượng: 40 epoch ≈ 3–6 h (experiments/*/notes.md); xin dư vừa phải
#SBATCH --output=logs/%x-%j.out          # relative to the submit dir; utils/slurm/submit.sh cd's to the project root first
#SBATCH --error=logs/%x-%j.err

set -eo pipefail

PROJECT="${SLURM_SUBMIT_DIR:-$PWD}"   # project root: submit through utils/slurm/submit.sh (it cd's there)
MODULE="${MODULE:-experiments.multitask_vmunet_arch.train}"
PY="${PY:-$PROJECT/../envs/silk/bin/python}"   # env "silk"; luôn gọi Python bằng đường dẫn đầy đủ
cd "$PROJECT"

echo "=== $(date '+%F %T') | USER=$USER HOST=$(hostname) JOB=$SLURM_JOB_ID NAME=$SLURM_JOB_NAME"
echo "CPUS=$SLURM_CPUS_PER_TASK MEM=${SLURM_MEM_PER_NODE:-?}MB CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

# --- môi trường: không activate, gọi thẳng Python của env bằng đường dẫn đầy đủ -------------------
if [ ! -x "$PY" ]; then
    echo "LỖI: không thấy Python của env: $PY (env chưa cài xong? hoặc đặt PY=...)" >&2
    exit 2
fi
export PATH="$(dirname "$PY"):$PATH"     # để các tiến trình con (ninja, pip, ...) cũng dùng đúng env
"$PY" - <<'PYEOF'
import torch, sys
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | cuda {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
sys.exit(0 if torch.cuda.is_available() else 3)
PYEOF

# --- lệnh train ---------------------------------------------------------------------------------
ARGS=(--gpu 0)    # trong job Slurm chỉ thấy đúng 1 GPU được cấp → chỉ số luôn là 0
if [ "${SMOKE:-}" = "1" ]; then
    ARGS+=(--smoke-test)
else
    if [ -z "${OUT_DIR:-}" ]; then echo "LỖI: thiếu OUT_DIR (hoặc đặt SMOKE=1)" >&2; exit 2; fi
    if [ -n "${RESUME:-}" ]; then
        if [ "$RESUME" = "auto" ]; then
            LAST=$(ls -1d "$OUT_DIR"/*/checkpoints/last.pth 2>/dev/null | sort | tail -n1 || true)
            if [ -z "$LAST" ]; then echo "LỖI: RESUME=auto nhưng không có last.pth trong $OUT_DIR" >&2; exit 3; fi
            RESUME=$(dirname "$(dirname "$LAST")")
        fi
        echo "Resume từ: $RESUME (nhớ truyền lại đúng --arch / --train-mix / --data-root trong TRAIN_ARGS)"
        ARGS+=(--resume "$RESUME")
    else
        ARGS+=(--out-dir "$OUT_DIR")
    fi
fi

echo "CMD: $PY -u -m $MODULE ${TRAIN_ARGS:-} ${ARGS[*]}"
"$PY" -u -m "$MODULE" ${TRAIN_ARGS:-} "${ARGS[@]}"
echo "=== $(date '+%F %T') | xong job $SLURM_JOB_ID"
