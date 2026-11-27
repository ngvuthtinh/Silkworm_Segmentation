#!/usr/bin/env bash
# Gửi utils/slurm/train.sbatch (hoặc file đặt trong SBATCH_FILE, vd utils/slurm/eval.sbatch để chấm điểm) lên Slurm: tạo logs/ trước (Slurm không tự tạo), rồi sbatch với các tùy chọn truyền thêm.
# Tham số của job truyền bằng biến môi trường, xem đầu file train.sbatch.
#   OUT_DIR=... TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
#     bash utils/slurm/submit.sh --job-name=arch_branch --time=12:00:00 [--dependency=afterany:<jobid>]
# In ra đúng một dòng "JOBID" ở cuối (để script khác bắt lấy). Chỉ chạy trên Gateway; không chạy việc nặng ở đây.
set -e
cd "$(dirname "$(readlink -f "$0")")/../.."
mkdir -p logs
ID=$(sbatch --parsable "$@" "${SBATCH_FILE:-utils/slurm/train.sbatch}")
ID=${ID%%;*}
echo "Đã gửi job $ID | log: logs/<job-name>-$ID.out | xem: squeue -u $USER | huỷ: scancel $ID" >&2
echo "$ID"
