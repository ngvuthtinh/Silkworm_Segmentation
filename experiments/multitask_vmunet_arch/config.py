"""
config.py — Siêu tham số cho các biến thể KIẾN TRÚC của VM-UNet + Spatial (baseline = `multitask_vmunet_spatialonly`).

Kế thừa nguyên `SpatialOnlyConfig`: loss, data, lr, epoch, batch, seed_thr... không đổi. Chỉ thêm `arch`, chọn cách đổi kiến trúc:

    base    giống hệt baseline (kiểm tra folder này tái tạo đúng baseline; dùng để đo nhiễu giữa các seed)
    deep3   encoder stage 3 sâu hơn: depths [2,2,2,2] → [2,2,4,2]
    branch  tách decoder: hai tầng decoder cuối + final_up nhân đôi; nhánh 1 ra thân/bệnh, nhánh 2 ra offset/σ/seed
    x0skip  nối skip 64×64 (skip_list[0], baseline bỏ phí) vào đầu ra tầng decoder cuối
    attn    thêm một khối self-attention toàn cục (6 đầu, MLP ×4, khởi tạo = phép đồng nhất) ở đầu ra layers_up[1] (16×16×384) của decoder

Họp 18/11: "nhúng tầng transformer" vào hai biến thể, mỗi lần đổi MỘT thứ so với biến thể gốc của nó:
    deep3_tf  = deep3 + đúng khối transformer của `attn` (cùng vị trí 16×16×384)             (so với deep3: thêm 1 khối transformer)
    attn_tf   = attn nhưng xếp 2 khối transformer thay vì 1 (cùng vị trí 16×16×384)            (so với attn: 1 → 2 khối)

Họp 27/11: nhúng transformer vào ĐƯỜNG NỐI skip và thử skip CHÉO, trên nền variant 2 (`deep3`, depths [2,2,4,2]). Gọi đường nối mới là "skip bridge":
    deep3_skipattn   skip đối xứng như cũ (+ cộng), rồi một khối cross-attention (decoder hỏi, skip encoder trả lời) ở mỗi tầng 8²/16²/32²
    deep3_skipx      skip CHÉO: mỗi tầng decoder nhận skip của tầng encoder KẾ TIẾP (độ phân giải cao hơn một bậc, thu nhỏ + chiếu kênh), thay cho skip đối xứng;
                     tầng cuối dùng được skip 64² (baseline bỏ phí)
    deep3_skipxattn  cả skip đối xứng lẫn skip chéo, rồi cross-attention trên cả hai nguồn
    deep3_skipaddx   (03/12) giữ skip đối xứng VÀ cộng thêm skip chéo, không attention; sửa điểm yếu của deep3_skipx (bản đó bỏ mất skip 8²)
    deep3_tf_*       như ba cấu hình trên nhưng xây trên `deep3_tf` (giữ khối transformer 16×16×384 của họp 18/11): deep3_tf_skipattn, deep3_tf_skipx, deep3_tf_skipxattn

Mỗi lần chỉ đổi MỘT thứ so với baseline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime

from experiments.multitask_vmunet_spatialonly.config import SpatialOnlyConfig

ARCHS = ("base", "deep3", "branch", "x0skip", "attn", "deep3_tf", "attn_tf", "deep3_skipattn", "deep3_skipx", "deep3_skipxattn",
         "deep3_tf_skipattn", "deep3_tf_skipx", "deep3_tf_skipxattn", "deep3_skipaddx")
ARCH_DEPTHS = {"deep3": [2, 2, 4, 2], "deep3_tf": [2, 2, 4, 2], "deep3_skipattn": [2, 2, 4, 2], "deep3_skipx": [2, 2, 4, 2],
               "deep3_skipxattn": [2, 2, 4, 2], "deep3_tf_skipattn": [2, 2, 4, 2], "deep3_tf_skipx": [2, 2, 4, 2],
               "deep3_tf_skipxattn": [2, 2, 4, 2], "deep3_skipaddx": [2, 2, 4, 2]}                        # các arch còn lại dùng depths mặc định [2, 2, 2, 2]
# skip bridge: links = nguồn skip của mỗi tầng decoder ("sym" = đối xứng như baseline, "shift" = skip chéo của tầng encoder kế tiếp), attn = thêm cross-attention
# tf_blocks = số khối transformer 16×16×384 của `attn`/`deep3_tf` giữ lại (0 = không có)
ARCH_SKIP = {"deep3_skipattn": {"links": ("sym",), "attn": True}, "deep3_skipx": {"links": ("shift",), "attn": False},
             "deep3_skipxattn": {"links": ("sym", "shift"), "attn": True},
             "deep3_tf_skipattn": {"links": ("sym",), "attn": True, "tf_blocks": 1}, "deep3_tf_skipx": {"links": ("shift",), "attn": False, "tf_blocks": 1},
             "deep3_tf_skipxattn": {"links": ("sym", "shift"), "attn": True, "tf_blocks": 1},
             "deep3_skipaddx": {"links": ("sym", "shift"), "attn": False}}
ARCH_ATTN_BLOCKS = {"attn": 1, "deep3_tf": 1, "attn_tf": 2}        # số khối transformer ở 16×16×384 (arch không có trong dict: không có khối nào)


@dataclass
class ArchConfig(SpatialOnlyConfig):
    arch: str = "base"

    def __post_init__(self) -> None:
        if self.arch not in ARCHS:
            raise ValueError(f"arch phải là một trong {ARCHS}, nhận {self.arch!r}")
        if self.arch in ARCH_DEPTHS:
            self.depths = list(ARCH_DEPTHS[self.arch])
        if not self.work_dir:
            self.work_dir = os.path.join("runs", "multitask_vmunet_arch", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
