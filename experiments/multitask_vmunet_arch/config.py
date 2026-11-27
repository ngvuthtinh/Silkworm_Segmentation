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

Mỗi lần chỉ đổi MỘT thứ so với baseline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime

from experiments.multitask_vmunet_spatialonly.config import SpatialOnlyConfig

ARCHS = ("base", "deep3", "branch", "x0skip", "attn", "deep3_tf", "attn_tf")
ARCH_DEPTHS = {"deep3": [2, 2, 4, 2], "deep3_tf": [2, 2, 4, 2]}   # các arch còn lại dùng depths mặc định [2, 2, 2, 2]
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
