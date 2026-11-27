# Hướng dẫn dùng GPU server qua Slurm (bản tóm tắt)

Nguồn: Khoa CNTT. Bản này đã bỏ tên tài khoản, mật khẩu và tên account Slurm; thay bằng `<USER>` và `<ACCOUNT>`.

## 1. Thông tin hệ thống

| Mục | Giá trị |
|---|---|
| Máy đăng nhập (Gateway/Login) | `<GATEWAY_IP>` |
| Máy chạy job | `gpu01` (Slurm tự cấp) |
| Loại tài khoản | Sinh viên, theo nhóm |
| Slurm account / QoS | `<ACCOUNT>` / `normal` |
| Hạn mức cả nhóm | 16 CPU, 32 GB RAM, 1 GPU A100 80GB, dùng chung cho 4 tài khoản |
| Giới hạn job | Tối đa 3 ngày/job; tối đa 4 job chạy cùng lúc/người |

**Quan trọng:** chỉ SSH vào Gateway. Không train trực tiếp trên Gateway và không SSH thẳng vào gpu01 để train. Mọi workload CPU/GPU phải submit qua Slurm.

## 2. Đăng nhập

```bash
ssh <USER>@<GATEWAY_IP>
```

## 3. Thư mục cá nhân

`/shared/users/<USER>`

- Dùng cho code, environment, checkpoint, log, output, dữ liệu.
- Người khác (kể cả cùng nhóm) không xem được file của bạn.
- Không `chmod 777`. Không đụng vào dữ liệu của tài khoản khác.
- Cần thư mục chia sẻ trong nhóm hoặc dataset dùng chung: liên hệ admin.

## 4. Upload code và dữ liệu

Từ Windows (file nhỏ):

```powershell
scp -r "D:\Path\MyProject" <USER>@<GATEWAY_IP>:/shared/users/<USER>/
```

Dataset lớn, chạy trong WSL (resume được):

```bash
rsync -rlt --partial --info=progress2 \
  -e "ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=6" \
  /mnt/d/Dataset/MyData/ \
  <USER>@<GATEWAY_IP>:/shared/users/<USER>/MyData/
```

## 5. Môi trường Python/Conda

```bash
conda create -p /shared/users/<USER>/envs/myenv python=3.11 -y
conda activate /shared/users/<USER>/envs/myenv
pip install <package theo project>
```

Setup nhẹ làm được trên Gateway; training hoặc xử lý nặng phải qua Slurm.

## 6. Kiểm tra nhanh bằng srun

CPU (kết quả `HOST` phải là `gpu01`):

```bash
srun --partition=cpu --cpus-per-task=2 --mem=2G --time=00:02:00 \
  bash -lc 'echo USER=$USER; echo HOST=$(hostname); id'
```

GPU A100 (phải thấy `NVIDIA A100-SXM4-80GB`):

```bash
srun --partition=cpu --gres=gpu:a100:1 --cpus-per-task=2 --mem=4G --time=00:05:00 \
  bash -lc 'hostname; echo CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; nvidia-smi -L'
```

Cả nhóm chỉ dùng 1 GPU tại một thời điểm. Nếu thành viên khác đang giữ GPU, job sẽ ở trạng thái chờ `PD` với lý do `AssocGrpGRES` và tự chạy khi GPU được trả.

## 7. Training dài: sbatch

Tạo `train.sbatch`:

```bash
#!/bin/bash
#SBATCH --job-name=mytrain
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=cpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00              # tối đa 3-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -e
cd /shared/users/<USER>/MyProject

# conda activate /shared/users/<USER>/envs/myenv

echo "HOST=$(hostname) JOB_ID=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

python -u train.py
```

Submit (tạo thư mục `logs` trước):

```bash
mkdir -p logs
sbatch train.sbatch
```

Sau khi submit có thể thoát SSH hoặc tắt laptop; job vẫn chạy trên gpu01.

## 8. Theo dõi và quản lý job

| Việc | Lệnh |
|---|---|
| Job của mình | `squeue -u <USER>` |
| Job của cả nhóm (ai đang giữ GPU) | `squeue -A <ACCOUNT>` |
| Lịch sử job | `sacct -u <USER> --starttime today` |
| Xem log | `tail -f logs/mytrain-<JOBID>.out` |
| Hủy job | `scancel <JOBID>` |

## 9. Request tài nguyên hợp lý

Chỉ xin CPU/RAM/GPU gần với nhu cầu thật. Một job xin hết 16 CPU / 32 GB sẽ chặn các thành viên khác.

| Loại việc | CPU | RAM | GPU |
|---|---|---|---|
| Kiểm tra code | 2 | 2-4G | 0 |
| Debug GPU | 2-4 | 4-8G | 1 |
| Training thông thường | 4-8 | 8-16G | 1 |
| Tối đa (cả nhóm) | 16 | 32G | 1 |

## 10. Checkpoint và resume

- Lưu checkpoint định kỳ, kèm optimizer state nếu cần resume đầy đủ.
- Log, checkpoint, output nằm trong `/shared/users/<USER>`.
- Job quá 3 ngày sẽ bị dừng: chia nhỏ training và resume từ checkpoint bằng job mới.
- Test resume trước khi chạy job dài.

## 11. Khi nào dùng tmux

Dùng cho rsync, download, cài environment, build package trên Gateway. Không dùng tmux thay cho Slurm để train GPU.

## 12. Không được làm

- Không chạy training nặng trực tiếp trên Gateway.
- Không SSH thẳng vào gpu01 để train.
- Không chia sẻ tài khoản/mật khẩu, kể cả với người cùng nhóm.
- Không tự `chmod/chgrp/chown` dữ liệu không thuộc quyền mình.
- Không chạy GPU job mà không khai báo `--time`.
- Không xin tài nguyên nhiều hơn nhu cầu thực tế.
- Không để dữ liệu tạm, checkpoint cũ, output không dùng chiếm storage lâu dài.

Khi gặp `Permission denied`: dừng lại và liên hệ admin, không tự đổi permission.

## 13. Checklist trước khi train

- [ ] Đang SSH vào Gateway.
- [ ] Code/dataset nằm trong `/shared/users/<USER>` (hoặc đường dẫn admin cấp).
- [ ] Environment đã activate.
- [ ] Đã test một batch nhỏ.
- [ ] Đã khai báo `--time` (không quá `3-00:00:00`).
- [ ] Đã xin CPU/RAM vừa đủ.
- [ ] Nếu cần GPU: có `--gres=gpu:a100:1`.
- [ ] Đã cấu hình checkpoint/resume.
- [ ] Biết log được lưu ở đâu.

## 14. Ghi chú bổ sung (không thuộc guide gốc)

- Template gốc để `conda activate` trong sbatch; trong shell không tương tác lệnh này thường lỗi. Dùng `source "$(conda info --base)/etc/profile.d/conda.sh"` trước khi activate, hoặc gọi thẳng `<đường dẫn env>/bin/python`.
- `--output=logs/...` yêu cầu thư mục `logs/` đã tồn tại trước khi `sbatch`; `mkdir -p logs` bên trong script không đủ.
- Qua Slurm, GPU được cấp sẽ đánh số lại từ 0: truyền `--gpu 0` cho script train, không dùng `--gpu 1`.
- Terminal và nút Run của VS Code (Remote-SSH) chạy trên Gateway: dùng terminal để gõ `srun`/`sbatch`, không chạy `python train.py` trực tiếp.
- Sau khi chạy xong, `sacct -j <JOBID> --format=JobID,Elapsed,MaxRSS,ReqMem,State` cho biết RAM và thời gian thật đã dùng, để chỉnh mức xin cho lần sau.
