#!/usr/bin/env bash
# Gửi 5 lần train trên data trộn (v3 có nhãn + dense_seg_v2 chưa biết bệnh) lên Slurm của trường.
# Bản cũ chạy 5 phiên tmux trên 2 GPU; server trường chỉ cho nhóm 1 GPU và bắt buộc qua Slurm
# (CLAUDE.md §3.0), nên mỗi lần train là một job sbatch, xếp NỐI TIẾP nhau (--dependency=afterany).
#
#   bash utils/launch_mix_runs.sh                    # gửi cả 5 job, chạy lần lượt
#   bash utils/launch_mix_runs.sh solov2_r50 ...     # chỉ gửi các job có tên liệt kê
#   DRY=1 bash utils/launch_mix_runs.sh              # chỉ in lệnh, không gửi
#   CK=Reports/Meeting_<ngày>/checkpoints bash ...   # nơi lưu run (mặc định Reports/Meeting_2026-10-30/checkpoints,
#                                                    #  tức nơi đã lưu 5 run gốc; run mới thì đặt CK theo buổi họp tới)
# Theo dõi: squeue -u $USER ; log: logs/<tên>-<jobid>.out ; một job chết giữa chừng thì chạy lại cùng lệnh với
#   RESUME=auto (xem utils/slurm/train.sbatch).
# Thời gian xin (--time) là ước lượng ĐÃ GẤP ĐÔI so với số đo/ước trong experiments/*/notes.md; chỉnh lại sau khi có số đo thật.
set -e
cd "$(dirname "$0")/.."
CK=${CK:-Reports/Meeting_2026-10-30/checkpoints}
MIX="--train-mix v3:1 dense_v2:8"
SOLO="--max-iter 40000"
PREV=""   # job trước đó, để nối tiếp

# submit <tên> <module> <tham số train.py> <--time>
submit() {
  local name=$1 module=$2 args=$3 tlim=$4
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]]; then return 0; fi
  local dep=()
  [ -n "$PREV" ] && dep=(--dependency=afterany:"$PREV")
  echo ">> $name  (module $module, time $tlim, out $CK/$name)"
  if [ -n "${DRY:-}" ]; then
    echo "   MODULE=$module OUT_DIR=$CK/$name TRAIN_ARGS=\"$args\" bash utils/slurm/submit.sh --job-name=mix_$name --time=$tlim ${dep[*]}"
    return 0
  fi
  mkdir -p "$CK/$name"
  PREV=$(MODULE=$module OUT_DIR=$CK/$name TRAIN_ARGS="$args" \
         bash utils/slurm/submit.sh --job-name="mix_$name" --time="$tlim" "${dep[@]}")
}

ONLY="$*"
#      tên                                        module                                         tham số                 time
submit solov2_r50                                 experiments.solov2.train                       "--variant r50 $SOLO"    08:00:00
submit solov2_mamba                               experiments.solov2.train                       "--variant mamba $SOLO"  12:00:00
submit solov2_vmunet                              experiments.solov2.train                       "--variant vmunet $SOLO" 14:00:00
submit multitask_vmunet_spatialemb_mix            experiments.multitask_vmunet_spatialemb.train  "$MIX"                   12:00:00
submit multitask_vmunet_spatialonly_mix           experiments.multitask_vmunet_spatialonly.train "$MIX"                   12:00:00
[ -z "${DRY:-}" ] && squeue -u "$USER" || true
