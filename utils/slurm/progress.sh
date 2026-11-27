#!/usr/bin/env bash
# Tiến độ các job train của mình: trạng thái Slurm, dòng tqdm mới nhất ("tổng=..%" = % của TOÀN BỘ số epoch), kết quả epoch gần nhất.
#   bash utils/slurm/progress.sh           # xem một lần
#   bash utils/slurm/progress.sh -w        # tự cập nhật mỗi 10 giây (Ctrl+C để thoát; job KHÔNG bị dừng)
#   INTERVAL=30 bash utils/slurm/progress.sh -w
# Chỉ hiện job đang chạy hoặc đang chờ; job chờ (PD) chưa có log nên không có thanh tiến độ.
cd "$(dirname "$(readlink -f "$0")")/../.."

show() {
  date '+%F %T'
  squeue -u "$USER"
  local ids; ids=$(squeue -h -u "$USER" -t RUNNING -o %i)
  [ -z "$ids" ] && echo && echo "(không có job nào đang chạy)"
  for id in $ids; do
    for f in logs/*-"$id".err; do
      [ -f "$f" ] || continue
      echo; echo "== job $id  ($f)"
      tail -c 3000 "$f" | tr '\r' '\n' | grep -E '^Epoch' | tail -1 | cut -c1-200
      grep -E '^  Ep ' "${f%.err}.out" 2>/dev/null | tail -2 | cut -c1-200
    done
  done
  echo; echo "== epoch đã xong (train_log.csv sửa trong 12 giờ gần đây):"
  find Reports -path '*/checkpoints/*/logs/train_log.csv' -mmin -720 2>/dev/null | while read -r c; do
    echo "$(( $(wc -l < "$c") - 1 ))/40  $c"
  done
}

if [ "$1" = "-w" ] || [ "$1" = "--watch" ]; then
  while true; do clear; show; sleep "${INTERVAL:-10}"; done
else
  show
fi
