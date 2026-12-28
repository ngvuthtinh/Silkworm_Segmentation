"""
model.py — Các biến thể kiến trúc của VM-UNet + Spatial. Đầu ra LUÔN là [B, 2 + 2 + n_sigma + 1, H, W] như `SpatialOnlyVMUNet`
(thân, bệnh, offset x/y, σ, seed), nên loss, hàm `split`, suy luận và chấm điểm dùng lại nguyên.

    base / deep3   cùng lớp `SpatialOnlyVMUNet` (deep3 chỉ khác `depths` trong config)
    branch         BranchVMUNet : encoder và 2 tầng decoder đầu dùng chung; 2 tầng decoder cuối + Final_PatchExpand nhân đôi.
                   Nhánh chính ra thân/bệnh (2 kênh), nhánh embedding ra offset/σ/seed (2 + n_sigma + 1 kênh).
    x0skip         X0SkipVMUNet : cộng thêm skip 64×64 (đầu ra patch embed, baseline bỏ phí) vào đầu ra tầng decoder cuối.
    attn           AttnVMUNet   : 1 khối transformer (self-attention toàn cục + MLP) ở decoder 16×16×384.
    deep3_tf       AttnVMUNet với depths [2,2,4,2] (= deep3 + 1 khối transformer).
    attn_tf        AttnVMUNet với 2 khối transformer xếp chồng (= attn, 1 → 2 khối).
    deep3_skipattn / deep3_skipx / deep3_skipxattn
                   SkipBridgeVMUNet (họp 27/11): xây lại đường nối skip: transformer (cross-attention) trong đường nối và/hoặc skip chéo.

Không sửa `models/vmunet`: các lớp con gọi lại các khối của VSSM (`forward_features`, `layers_up`, `final_up`, `final_conv`).
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.multitask_vmunet_arch.config import ARCH_ATTN_BLOCKS, ARCH_SKIP
from experiments.multitask_vmunet_spatialonly.model import N_BASE, SpatialOnlyVMUNet

__all__ = ["AttnVMUNet", "BranchVMUNet", "SkipBridgeVMUNet", "X0SkipVMUNet", "build_model", "count_params"]


def _init_embedding_conv(conv: nn.Conv2d, n_sigma: int) -> None:
    """Giống SpatialOnlyVMUNet: offset khởi đầu = 0 (weight 0, bias 0), σ thô khởi đầu = 1 (weight 0, bias 1); kênh seed để mặc định."""
    with torch.no_grad():
        conv.weight[: 2 + n_sigma].fill_(0)
        conv.bias[:2].fill_(0)
        conv.bias[2: 2 + n_sigma].fill_(1)


def _resize_like(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return out if out.shape[-2:] == x.shape[-2:] else F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


class BranchVMUNet(SpatialOnlyVMUNet):
    """Tách decoder: chung tới hết `layers_up[1]` (16×16), rồi hai nhánh độc lập (32×32 → 64×64 → 256×256)."""

    N_SHARED = 2                                          # số tầng decoder dùng chung (layers_up[0], layers_up[1])

    def __init__(self, n_sigma: int = 2, depths: list[int] | None = None, depths_decoder: list[int] | None = None,
                 drop_path_rate: float = 0.2):
        super().__init__(n_sigma, depths, depths_decoder, drop_path_rate)
        bb = self.backbone
        self.emb_layers_up = nn.ModuleList([copy.deepcopy(bb.layers_up[i]) for i in range(self.N_SHARED, len(bb.layers_up))])
        self.emb_final_up = copy.deepcopy(bb.final_up)
        c_in = bb.final_conv.in_channels
        bb.final_conv = nn.Conv2d(c_in, N_BASE, 1)                                  # nhánh chính: chỉ thân, bệnh
        self.emb_final_conv = nn.Conv2d(c_in, 2 + n_sigma + 1, 1)                   # nhánh embedding: offset, σ, seed
        _init_embedding_conv(self.emb_final_conv, n_sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        h, skip = bb.forward_features(x)
        for i in range(self.N_SHARED):
            h = bb.layers_up[i](h if i == 0 else h + skip[-i])
        hm, he = h, h
        for j, i in enumerate(range(self.N_SHARED, len(bb.layers_up))):
            hm = bb.layers_up[i](hm + skip[-i])
            he = self.emb_layers_up[j](he + skip[-i])
        main = bb.final_conv(bb.final_up(hm).permute(0, 3, 1, 2))
        emb = self.emb_final_conv(self.emb_final_up(he).permute(0, 3, 1, 2))
        return _resize_like(torch.cat([main, emb], dim=1), x)


class X0SkipVMUNet(SpatialOnlyVMUNet):
    """Cộng `skip_list[0]` (64×64×96, đầu ra patch embed) vào đầu ra tầng decoder cuối, như các skip còn lại (cộng, không nối kênh)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        h, skip = bb.forward_features(x)
        h = bb.forward_features_up(h, skip)
        h = bb.forward_final(h + skip[0])
        return _resize_like(h, x)


def _sincos_2d(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Mã vị trí sin/cos 2D cố định, [h*w, dim]; tính theo cỡ bản đồ nên đổi cỡ ảnh (256² → 512²) vẫn dùng được."""
    q = dim // 4
    freq = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32), torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    ang_y, ang_x = ys.reshape(-1, 1) * freq, xs.reshape(-1, 1) * freq
    return torch.cat([ang_y.sin(), ang_y.cos(), ang_x.sin(), ang_x.cos()], dim=1).to(dtype)


class GlobalAttnBlock(nn.Module):
    """Một khối transformer (pre-norm self-attention + MLP) trên bản đồ [B, H, W, C]: mọi vị trí trao đổi thông tin với mọi vị trí.
    Mã vị trí chỉ cộng vào q, k. Lớp chiếu ra của attention và của MLP khởi tạo = 0 nên lúc bắt đầu khối là phép đồng nhất (mạng khởi động như baseline)."""

    def __init__(self, dim: int, heads: int = 6, mlp_ratio: int = 4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        t = self.norm1(x).reshape(b, h * w, c)
        qk = t + _sincos_2d(h, w, c, t.device, t.dtype)
        x = x + self.attn(qk, qk, t, need_weights=False)[0].reshape(b, h, w, c)
        return x + self.mlp(self.norm2(x))


class AttnVMUNet(SpatialOnlyVMUNet):
    """Thêm một khối self-attention toàn cục ở bản đồ 16×16×384 (đầu ra `layers_up[1]`, trước khi cộng skip tiếp theo), nơi các mảnh của một con
    có thể trao đổi thông tin để thống nhất một tâm. Phần còn lại giống baseline.

    `n_blocks` khối xếp chồng. Khối đầu giữ tên `global_attn`, các khối sau nằm trong `global_attn_extra` (rỗng khi n_blocks = 1), nên
    checkpoint của `attn` cũ (1 khối) vẫn nạp được. Mọi khối đều khởi tạo = phép đồng nhất."""

    def __init__(self, n_sigma: int = 2, depths: list[int] | None = None, depths_decoder: list[int] | None = None,
                 drop_path_rate: float = 0.2, n_blocks: int = 1):
        super().__init__(n_sigma, depths, depths_decoder, drop_path_rate)
        self.global_attn = GlobalAttnBlock(384)                                      # kênh của bản đồ 16×16 (dims 96/192/384/768)
        self.global_attn_extra = nn.ModuleList([GlobalAttnBlock(384) for _ in range(n_blocks - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        h, skip = bb.forward_features(x)
        for i, layer_up in enumerate(bb.layers_up):
            h = layer_up(h) if i == 0 else layer_up(h + skip[-i])
            if i == 1:                                                           # đầu ra tầng decoder thứ hai: 16×16×384
                h = self.global_attn(h)
                for blk in self.global_attn_extra:
                    h = blk(h)
        return _resize_like(bb.forward_final(h), x)


def _resample(s: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """[B, h, w, C] → [B, H, W, C]: thu nhỏ bằng trung bình vùng, phóng to bằng nội suy song tuyến."""
    if tuple(s.shape[1:3]) == tuple(hw):
        return s
    t = s.permute(0, 3, 1, 2)
    t = F.adaptive_avg_pool2d(t, hw) if s.shape[1] > hw[0] else F.interpolate(t, size=hw, mode="bilinear", align_corners=False)
    return t.permute(0, 2, 3, 1)


class SkipBridge(nn.Module):
    """Đường nối encoder → decoder tại một tầng. Baseline: `x + skip`. Ở đây:
      - mỗi nguồn skip được đưa về cỡ và số kênh của decoder (nguồn đối xứng "sym" cùng cỡ, giữ nguyên; nguồn chéo "shift" được thu nhỏ + chiếu kênh),
      - cộng các nguồn vào x,
      - `attn`: một khối cross-attention (query = đặc trưng decoder đã cộng, key/value = các nguồn skip, mã vị trí sin/cos cho q, k), cộng dư, thêm MLP nhẹ.
    Khi có cả "sym" và "attn" thì phép chiếu của nguồn chéo và lớp ra của attention/MLP khởi tạo = 0, nên lúc đầu đường nối = `x + skip` như baseline."""

    def __init__(self, dim: int, src_dims: list[int], kinds: tuple[str, ...], attn: bool, heads: int = 6, mlp_ratio: int = 1):
        super().__init__()
        self.kinds, self.use_attn = kinds, attn
        self.proj = nn.ModuleList()
        for c, kind in zip(src_dims, kinds):
            if kind == "sym":
                self.proj.append(nn.Identity())
            else:
                lin = nn.Linear(c, dim)
                if "sym" in kinds:                                     # đường nối đã có skip đối xứng: nguồn chéo khởi đầu = 0
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)
                self.proj.append(lin)
        if attn:
            self.norm_q, self.norm_kv, self.norm_m = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.xattn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
            for m in (self.xattn.out_proj, self.mlp[2]):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, srcs: list[torch.Tensor]) -> torch.Tensor:
        b, h, w, c = x.shape
        feats = [p(_resample(s, (h, w))) for p, s in zip(self.proj, srcs)]
        out = x
        for f in feats:
            out = out + f
        if self.use_attn:
            pos = _sincos_2d(h, w, c, x.device, x.dtype)
            q = self.norm_q(out).reshape(b, h * w, c) + pos
            kv = torch.cat([self.norm_kv(f).reshape(b, h * w, c) for f in feats], dim=1)
            k = kv + pos.repeat(len(feats), 1)
            out = out + self.xattn(q, k, kv, need_weights=False)[0].reshape(b, h, w, c)
            out = out + self.mlp(self.norm_m(out))
        return out


class SkipBridgeVMUNet(SpatialOnlyVMUNet):
    """Xây lại các đường nối skip của VSSM. Baseline cộng `skip_list[-i]` vào đầu vào của `layers_up[i]` (i = 1, 2, 3: 8², 16², 32²).
    Ở đây mỗi tầng i dùng một `SkipBridge` với nguồn "sym" = skip_list[4 - i] (cùng cỡ, như baseline) và/hoặc "shift" = skip_list[3 - i]
    (tầng encoder kế tiếp, cỡ lớn hơn một bậc; tầng i = 3 nhận skip 64², vốn bị baseline bỏ phí)."""

    def __init__(self, n_sigma: int = 2, depths: list[int] | None = None, depths_decoder: list[int] | None = None,
                 drop_path_rate: float = 0.2, links: tuple[str, ...] = ("sym",), attn: bool = False, tf_blocks: int = 0):
        super().__init__(n_sigma, depths, depths_decoder, drop_path_rate)
        self.links = tuple(links)
        # `tf_blocks` > 0: giữ khối transformer 16×16×384 của AttnVMUNet (cùng tên tham số `global_attn`, `global_attn_extra`)
        self.global_attn = GlobalAttnBlock(384) if tf_blocks > 0 else None
        self.global_attn_extra = nn.ModuleList([GlobalAttnBlock(384) for _ in range(max(tf_blocks - 1, 0))])
        dims = self.backbone.dims                                      # [96, 192, 384, 768]
        self.bridges = nn.ModuleList()
        for i in (1, 2, 3):
            src_idx = [4 - i if k == "sym" else 3 - i for k in self.links]
            self.bridges.append(SkipBridge(dims[4 - i], [dims[j] for j in src_idx], self.links, attn))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        h, skip = bb.forward_features(x)
        for i, layer_up in enumerate(bb.layers_up):
            if i == 0:
                h = layer_up(h)
            else:
                h = layer_up(self.bridges[i - 1](h, [skip[4 - i] if k == "sym" else skip[3 - i] for k in self.links]))
            if i == 1 and self.global_attn is not None:                  # đầu ra layers_up[1] (16×16×384), như AttnVMUNet
                h = self.global_attn(h)
                for blk in self.global_attn_extra:
                    h = blk(h)
        return _resize_like(bb.forward_final(h), x)


def build_model(cfg) -> SpatialOnlyVMUNet:
    args = (cfg.n_sigma, cfg.depths, cfg.depths_decoder, cfg.drop_path_rate)
    if cfg.arch in ARCH_SKIP:
        return SkipBridgeVMUNet(*args, **ARCH_SKIP[cfg.arch])
    if cfg.arch in ARCH_ATTN_BLOCKS:                                                 # attn, deep3_tf, attn_tf (depths đã do cfg đặt)
        return AttnVMUNet(*args, n_blocks=ARCH_ATTN_BLOCKS[cfg.arch])
    if cfg.arch == "branch":
        return BranchVMUNet(*args)
    if cfg.arch == "x0skip":
        return X0SkipVMUNet(*args)
    return SpatialOnlyVMUNet(*args)                                                  # base, deep3


def count_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6
