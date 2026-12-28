# multitask_vmunet_arch — biến thể kiến trúc của VM-UNet + Spatial

Kế hoạch: `Reports/Meeting_2026-11-18/PLAN.md`. Baseline: `multitask_vmunet_spatialonly` (chính thức: bản train v3 + ảnh dày, `spatialonly_mix`).

**Quy tắc (quyết định 30/10):** giữ nguyên loss spatial embedding, data, tối ưu, cách gom cụm; mỗi lần chỉ đổi MỘT thứ về kiến trúc.
Mục tiêu: con bị che từ 3 mảnh trở lên (baseline nhận đúng 73.5%, bị tách đôi 18.7%) mà không tăng gộp nhầm (4.7/100) và không tụt `e2e_f1` (0.903).

## Các `--arch`

| `--arch` | Mã | Thay đổi duy nhất so với baseline | Tham số (đo bằng `test_arch.py`) |
|---|---|---|---|
| `base` | — | không đổi (kiểm tra tái tạo baseline; đo nhiễu giữa các seed) | 27.43 M |
| `branch` | 2a | tách decoder: chung tới `layers_up[1]`, rồi 2 tầng decoder cuối + `Final_PatchExpand` nhân đôi. Nhánh chính ra thân/bệnh (2 kênh), nhánh embedding ra offset/σ/seed (5 kênh) | 28.62 M (+1.19 M) |
| `deep3` | 2b | encoder stage 3 sâu hơn: `depths` [2,2,2,2] → [2,2,4,2] | 29.82 M (+2.39 M) |
| `x0skip` | 2c | cộng thêm skip 64×64 (`skip_list[0]`, baseline bỏ phí) vào đầu ra tầng decoder cuối | 27.43 M (+0.00 M) |
| `attn` | 2d | thêm một khối self-attention toàn cục (6 đầu, MLP ×4, mã vị trí sin/cos, khởi tạo = phép đồng nhất) sau `layers_up[1]` (16×16×384) | 29.20 M (+1.77 M) |
| `deep3_tf` | 3a | **deep3 + một khối transformer** (đúng khối của `attn`, cùng vị trí 16×16×384, khởi tạo = phép đồng nhất). So với `deep3`: chỉ thêm khối transformer | 31.59 M (+4.17 M, đo bằng `test_arch`) |
| `attn_tf` | 3b | **`attn` với 2 khối transformer xếp chồng** thay vì 1 (cùng vị trí 16×16×384). So với `attn`: 1 → 2 khối | 30.98 M (+3.55 M, đo bằng `test_arch`) |
| `deep3_skipattn` | 4a | **skip bridge có transformer** (họp 27/11), trên nền `deep3`: giữ skip đối xứng (cộng), rồi thêm một khối **cross-attention** (query = đặc trưng decoder, key/value = skip encoder, MLP nhẹ) ở mỗi tầng nối 8²/16²/32². Lớp ra khởi tạo = 0 nên lúc đầu giống `deep3` (đã kiểm: sai khác 0.0). So với `deep3`: chỉ thêm cross-attention vào đường nối | 34.48 M (+4.66 M so với `deep3`) |
| `deep3_skipx` | 4b | **skip chéo** (họp 27/11), trên nền `deep3`: mỗi tầng decoder nhận skip của tầng encoder **kế tiếp** (cỡ lớn hơn một bậc, thu nhỏ bằng trung bình vùng + chiếu kênh bằng Linear) thay cho skip đối xứng; tầng cuối dùng được skip 64×64 mà baseline bỏ phí. So với `deep3`: đổi nguồn skip | 30.21 M (+0.39 M so với `deep3`) |
| `deep3_skipxattn` | 4c | **cả hai**: skip đối xứng + skip chéo, rồi cross-attention trên cả hai nguồn. Nguồn chéo và lớp ra attention khởi tạo = 0 (lúc đầu giống `deep3`) | 34.87 M (+5.05 M so với `deep3`) |
| `deep3_tf_skipattn` | 5a | như 4a nhưng xây trên **`deep3_tf`**: giữ khối transformer 16×16×384 (họp 18/11) và thêm cross-attention vào đường nối. Lúc đầu giống `deep3_tf` (sai khác 0.0). So với `deep3_tf`: chỉ thêm cross-attention vào đường nối | 36.25 M (+4.66 M so với `deep3_tf`) |
| `deep3_tf_skipx` | 5b | như 4b trên `deep3_tf`: skip chéo thay skip đối xứng. So với `deep3_tf`: đổi nguồn skip (khác `deep3_tf` ngay từ đầu vì bỏ skip đối xứng) | 31.98 M (+0.39 M) |
| `deep3_tf_skipxattn` | 5c | như 4c trên `deep3_tf`: skip đối xứng + chéo + cross-attention. Lúc đầu giống `deep3_tf` | 36.64 M (+5.05 M) |
| `deep3_skipaddx` | 6 | (03/12) sửa 4b: **giữ** skip đối xứng (gồm 8²) và **cộng thêm** skip chéo, không attention; nhánh chéo khởi tạo = 0 nên lúc đầu giống `deep3` (sai khác 0.0). So với `deep3`: chỉ thêm skip chéo. Lưu ý: `deep3_skipx` đã bỏ mất skip 8² (đầu ra stage được làm sâu), vì `forward_features` cất skip trước khi chạy stage | 30.21 M (+0.39 M so với `deep3`) |

Hai arch `*_tf` thực hiện quyết định họp 18/11 ("nhúng tầng transformer vào hai biến thể", `meetings/2026-11-18.md`); hai biến thể được chọn là `deep3` và `attn`. `attn_tf` đặt khối thứ hai ngay sau khối thứ nhất để chỉ đổi một thứ (số khối), không đổi vị trí. Khối đầu giữ tên `global_attn`, khối thêm nằm trong `global_attn_extra`, nên checkpoint `attn` cũ vẫn nạp được. **Chưa train, chưa chạy `test_arch` (môi trường `silk` chưa cài xong khi viết code).**

Kết quả `attn` (một seed, 13/11): nhận đúng con ≥3 mảnh 71.7% (baseline 73.7 ± 0.3%), ảnh dày 512² 0.865 (baseline 0.884 ± 0.005): không cải thiện. Vùng nhìn hiệu dụng của baseline đã phủ 99% cặp mảnh cùng con (`Reports/Meeting_2026-11-18/results/vmunet/analysis/receptive_field.md`).

`branch`, `attn`, `deep3_tf`, `attn_tf` và `x0skip` được cài bằng lớp con của `SpatialOnlyVMUNet` (`model.py`), không sửa `models/vmunet`. Đầu ra luôn `[B, 7, H, W]` nên loss, `split`, suy luận và chấm điểm dùng lại nguyên.
Hai nhánh của `branch` khởi tạo bằng sao chép (`deepcopy`) hai tầng decoder cuối đã khởi tạo, nên bắt đầu giống nhau và tách ra khi train.

### Skip bridge (họp 27/11: "build lại phần skip connection, nhúng transformer vào đường nối")

Tên gọi đề xuất cho phần đường nối mới: **skip bridge**. Trong VM-UNet, decoder cộng `skip_list[-i]` vào đầu vào của `layers_up[i]` (i = 1, 2, 3: bản đồ 8², 16², 32²); baseline là cộng thuần túy đối xứng (encoder cỡ k ↔ decoder cỡ k) và bỏ phí skip 64². `SkipBridge` thay phép cộng đó: mỗi nguồn skip được đưa về cỡ và số kênh của decoder, cộng vào, và nếu `attn` thì thêm một khối cross-attention. Họ 4 xây trên `deep3`, họ 5 xây trên `deep3_tf` (khối transformer 16² giữ lại; `deep3_tf` là bản tốt nhất ở 27/11), mỗi họ tách riêng từng yếu tố: **chỉ attention** (a), **chỉ chéo** (b), **cả hai** (c). "Explore đừng bias": `ARCH_SKIP` trong `config.py` khai báo `links` (nguồn skip) và `attn`, nên thêm cấu hình mới (ví dụ chéo xa hơn, attention ở tầng 64²) chỉ cần thêm một dòng.

## File

| File | Việc |
|---|---|
| `config.py` | `ArchConfig` = `SpatialOnlyConfig` + `arch` (`deep3` đổi `depths`) |
| `model.py` | `BranchVMUNet`, `X0SkipVMUNet`, `AttnVMUNet` (+ `GlobalAttnBlock`), `SkipBridgeVMUNet` (+ `SkipBridge`), `build_model(cfg)`, `count_params` |
| `train.py` | bản sao `spatialonly/train.py` + `--arch`, `--seed` (loss, optimizer, chọn `best.pth` bằng `e2e_f1` giống hệt) |
| `evaluate.py`, `inference.py` | nạp model theo `arch` trong `config.yaml` của run; `run_eval`, `spatial_instances`, `predict` dùng lại từ spatialonly |
| `test_arch.py` | kiểm tra không cần data: kích thước đầu ra, số tham số, khởi tạo offset/σ, gradient chạm mọi tham số |

## Lệnh

**Server trường: mọi lệnh dưới đây chạy trong job Slurm, không chạy trên Gateway** (CLAUDE.md §3.0). Trong job chỉ thấy đúng 1 GPU nên `--gpu 0`. Gửi job bằng `utils/slurm/submit.sh` (template `utils/slurm/train.sbatch`, mặc định `MODULE=experiments.multitask_vmunet_arch.train`):

```bash
# 1. kiểm tra nhanh, không cần data (xin 1 GPU 15 phút)
srun --partition=cpu --gres=gpu:a100:1 --cpus-per-task=2 --mem=4G --time=00:15:00 bash -lc \
  'cd /shared/users/<USER>/user_NVTT/Silkworm_Segmentation && /shared/users/<USER>/user_NVTT/envs/silk/bin/python -m experiments.multitask_vmunet_arch.test_arch --gpu 0'
# 2. smoke test: 5 batch train + 3 batch val
SMOKE=1 TRAIN_ARGS="--arch branch --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=smoke_branch --time=00:15:00 --cpus-per-task=4 --mem=8G
# 3. train thật, cùng data với baseline spatialonly_mix (bạn tự gửi; --time ≤ 3 ngày)
OUT_DIR=Reports/Meeting_<ngày họp>/checkpoints/multitask_vmunet_arch_branch \
TRAIN_ARGS="--arch branch --seed 42 --train-mix v3:1 dense_v2:8" \
  bash utils/slurm/submit.sh --job-name=arch_branch --time=12:00:00
# 4. job bị dừng (hết --time, server khởi động lại): tiếp tục đúng run đó, TRAIN_ARGS giữ nguyên
RESUME=auto OUT_DIR=<như 3> TRAIN_ARGS="<như 3>" bash utils/slurm/submit.sh --job-name=arch_branch_r2 --time=12:00:00
```
Log: `logs/<job-name>-<jobid>.out`. Các run 14/11 ở trên được train trên server cũ bằng `tmux`.

Mỗi run phải có `--train-mix v3:1 dense_v2:8` (như baseline); nếu quên thì chạy trên v3 thuần và không so sánh được với `spatialonly_mix`.
`--resume <thư mục run>` yêu cầu truyền lại `--arch` và `--train-mix` đúng như run cũ (khác `arch` thì dừng).

## Computation cost (họp 27/11)

`measure_cost.py` đo cho mọi `--arch` (không cần checkpoint hay data): tham số, **GMACs** (quy ước fvcore, phần quét `selective_scan` của Mamba cộng riêng bằng công thức của VMamba vì `FlopCounterMode` không thấy kernel CUDA), độ trễ inference (batch 1, AMP và fp32), thông lượng và VRAM batch 8, và ms/bước + VRAM của một bước train (AdamW, AMP). Mặc định đo ở 256² và 512² (ảnh dày). Ghi `computation_cost.md/.json`.

```bash
OUT_DIR=Reports/Meeting_2026-11-27/results/vmunet/analysis/computation_cost MODULE=experiments.multitask_vmunet_arch.measure_cost \
  bash utils/slurm/submit.sh --job-name=cost --time=00:30:00 --cpus-per-task=4 --mem=16G
SMOKE=1 MODULE=experiments.multitask_vmunet_arch.measure_cost bash utils/slurm/submit.sh --job-name=cost_smoke --time=00:10:00 --cpus-per-task=4 --mem=8G   # chạy thử
```
Chạy qua Slurm, một GPU; không chạy khi một job train đang giữ GPU của nhóm (độ trễ sẽ sai). Cần kernel `mamba_ssm`: không có thì script dừng. Đã chạy 27/11 (job 441, 7 arch; job 448, 10 arch), 02/12 (job 512, 13 arch) và 03/12 (job 533, cả 14 arch); kết quả ở `Reports/Meeting_2026-11-27/results/vmunet/analysis/computation_cost/computation_cost.md`. Lần đầu cột VRAM sai (bộ nhớ model trước còn sót, tăng dần theo thứ tự arch); đã sửa bằng cách trừ phần bộ nhớ còn sót, nên VRAM của job 441 không dùng được.

## Chấm điểm và đo nhiễu

- Ngưỡng `seed_thr` chọn trên `v3:valid` cho TỪNG run (quy tắc của `eval_mix_models.py`), rồi chấm các tập khác một lần. Baseline dùng 0.9.
- Nhóm con bị che từ 3 mảnh chỉ có 166 con (sai số khoảng ±3.4 điểm phần trăm): chạy `--arch base` với 2 seed khác để biết nhiễu thật của baseline, rồi mới so các biến thể.
- Mọi run: kiểm tra 2 ảnh `data/test_real` (báo cả xác suất kênh thân).

## Kết quả (14/11; `v3:test`, một seed mỗi biến thể; số đầy đủ ở `Reports/Meeting_2026-11-18/results/vmunet/analysis/arch_comparison.md`)

Baseline 3 seed (`spatialonly_mix`, `arch_base_s1`, `arch_base_s2`): `e2e_f1` `test` 0.903 ± 0.003, nhận đúng con ≥3 mảnh 73.7 ± 0.3%, `test_real` 0.983 ± 0.004, ảnh dày 512² 0.884 ± 0.005.

| `--arch` | `e2e_f1` test | ≥3 mảnh nhận đúng | `e2e_f1` test_real | `e2e_f1` ảnh dày 512² |
|---|---|---|---|---|
| `branch` | 0.915 | 77.1% | 0.982 | 0.879 |
| `deep3` | 0.914 | 75.9% | 0.982 | 0.880 |
| `attn` | 0.908 | 71.7% | 0.986 | 0.865 |
| `x0skip` | chưa chạy | | | |
| `deep3_tf` (27/11) | 0.926 | xem `Reports/Meeting_2026-11-27/results/vmunet/analysis/arch_comparison.md` | 0.992 | 0.879 |
| `attn_tf` (27/11) | 0.919 | xem như trên | 0.986 | 0.858 |
| `deep3_skipattn` (02/12) | 0.915 | 74.7% | 0.989 | 0.856 |
| `deep3_skipx` (02/12) | 0.898 | 69.9% | 0.984 | 0.869 |
| `deep3_skipxattn` (02/12) | 0.912 | 75.9% | 0.989 | 0.866 |
| `deep3_tf_skipattn` (02/12) | 0.923 | 76.5% | 0.989 | 0.886 |
| `deep3_skipaddx` (03/12) | 0.912 | 74.1% | 0.992 | 0.884 |
| `deep3_tf_skipx`, `deep3_tf_skipxattn` | chưa train | | | |

Đọc: hai biến thể đầu hơn baseline trên ảnh ghép (vượt nhiễu ±0.003) nhưng không hơn ở ảnh thật và ảnh dày; `attn` không giúp nhóm ≥3 mảnh và kém hơn ở ảnh dày. Vùng nhìn hiệu dụng của baseline đã phủ 99% cặp mảnh cùng con (`receptive_field.md`), nên thiếu ngữ cảnh toàn cục không phải nguyên nhân chính. Mỗi biến thể một seed.
