"""
measure_cost.py — Đo CHI PHÍ TÍNH TOÁN (computation cost) của baseline và các biến thể kiến trúc (họp 18/11: "so sánh computation cost").

Với mỗi `--arch` và mỗi kích thước ảnh, đo trên GPU (model khởi tạo ngẫu nhiên, không cần checkpoint hay data):
    - tham số (triệu)
    - GMACs của một lần forward, batch 1 (xem "Quy ước FLOPs" bên dưới)
    - độ trễ inference (ms/ảnh, batch 1) với AMP fp16 và fp32
    - thông lượng (ảnh/giây, batch `--batch`) với AMP và VRAM đỉnh khi inference
    - bước train (forward + backward + AdamW, batch `--train-batch`, AMP): ms/bước và VRAM đỉnh

Quy ước FLOPs (quan trọng khi so với bài báo):
    - Số báo cáo là **GMACs** (một phép nhân-cộng = 1), cùng quy ước fvcore mà VMamba/VM-UNet/Swin-UNet gọi là "GFLOPs".
      Cột "GFLOPs (=2×MACs)" là cùng số nhân 2, theo quy ước của torch.
    - `torch.utils.flop_counter.FlopCounterMode` đếm conv, matmul, attention nhưng KHÔNG thấy kernel CUDA `selective_scan` của Mamba.
      Phần scan được cộng riêng bằng công thức của chính VMamba (`flops_selective_scan_ref` trong models/vmunet/.../vmamba.py),
      bằng cách chèn một lớp bọc quanh `selective_scan_fn` để ghi lại kích thước mỗi lần gọi (cột "trong đó scan").
    - Không đếm phép từng phần tử (LayerNorm, SiLU, softmax, nội suy): đúng như cách các bài báo thường làm.
    - Độ trễ và VRAM phụ thuộc GPU, batch, độ phân giải, AMP; ghi kèm trong báo cáo. Tham số train dùng đầu vào ngẫu nhiên, nên VRAM
      train chỉ là ước lượng (train thật có thêm dataloader, loss spatial embedding và ảnh ghép).

Chạy trên server trường (CLAUDE.md §3.0): KHÔNG chạy trên Gateway.
    OUT_DIR=Reports/Meeting_2026-11-27/results/vmunet/analysis/computation_cost \
    MODULE=experiments.multitask_vmunet_arch.measure_cost \
      bash utils/slurm/submit.sh --job-name=cost --time=00:30:00 --cpus-per-task=4 --mem=16G
    SMOKE=1 MODULE=experiments.multitask_vmunet_arch.measure_cost bash utils/slurm/submit.sh --job-name=cost_smoke --time=00:10:00 --cpus-per-task=4 --mem=8G
Hoặc trực tiếp trong srun:  <python của env> -m experiments.multitask_vmunet_arch.measure_cost --gpu 0 [--archs base deep3 ...]

Cần: kernel CUDA `selective_scan` của mamba_ssm (không có thì VMamba rơi về vòng lặp PyTorch chậm ~18 s/bước, số đo vô nghĩa nên script dừng).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
from datetime import datetime
from pathlib import Path

import torch
from torch.amp import GradScaler
from torch.utils.flop_counter import FlopCounterMode

from experiments.multitask_vmunet_arch.config import ARCHS, ArchConfig
from experiments.multitask_vmunet_arch.model import build_model, count_params

import vmunet.vmamba as vm   # đã nằm trong sys.path nhờ experiments.multitask_vmunet.model

DEFAULT_OUT = "Reports/Meeting_2026-11-27/results/vmunet/analysis/computation_cost"
GIB = 2 ** 30


class ScanCounter:
    """Ghi lại số MAC của `selective_scan_fn` (kernel CUDA mà FlopCounterMode không thấy), dùng công thức của VMamba."""

    def __init__(self) -> None:
        self.macs = 0.0
        self.calls = 0
        self._cache: dict[tuple[int, int, int, int], float] = {}

    def __enter__(self) -> "ScanCounter":
        self._orig = vm.selective_scan_fn
        orig, counter = self._orig, self

        def wrapped(u, delta, A, B, C, *args, **kwargs):          # u: [batch, K*d_inner, L]; A: [K*d_inner, d_state]
            b, d, l = u.shape
            key = (b, d, l, A.shape[1])
            if key not in counter._cache:
                counter._cache[key] = float(vm.flops_selective_scan_ref(B=b, L=l, D=d, N=A.shape[1], with_D=True, with_Z=False, with_Group=True))
            counter.macs += counter._cache[key]
            counter.calls += 1
            return orig(u, delta, A, B, C, *args, **kwargs)

        vm.selective_scan_fn = wrapped
        return self

    def __exit__(self, *exc) -> None:
        vm.selective_scan_fn = self._orig


def count_gmacs(model: torch.nn.Module, size: int, dev: torch.device) -> dict:
    """GMACs của một forward, batch 1, fp32. Chạy với grad bật (không backward) để nn.MultiheadAttention không rẽ sang đường nhanh
    (một phép native mà FlopCounterMode không đếm); model vẫn ở chế độ eval."""
    model.eval()
    x = torch.randn(1, 3, size, size, device=dev)
    with ScanCounter() as sc, FlopCounterMode(display=False) as fc, torch.enable_grad(), torch.autocast("cuda", enabled=False):
        model(x)
    torch_macs = fc.get_total_flops() / 2
    total = (torch_macs + sc.macs) / 1e9
    return {"gmacs": total, "gmacs_scan": sc.macs / 1e9, "gmacs_torch": torch_macs / 1e9, "scan_calls": sc.calls}


@torch.no_grad()
def bench_infer(model: torch.nn.Module, size: int, batch: int, amp: bool, warmup: int, iters: int, dev: torch.device, base_bytes: int = 0) -> dict:
    model.eval()
    x = torch.randn(batch, 3, size, size, device=dev)

    def run() -> None:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(x)

    for _ in range(warmup):
        run()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        run()
        e.record()
        torch.cuda.synchronize(dev)
        times.append(s.elapsed_time(e))
    med = statistics.median(times)
    return {"ms_batch": med, "ms_per_img": med / batch, "img_per_s": 1000.0 * batch / med, "peak_gib": (torch.cuda.max_memory_allocated(dev) - base_bytes) / GIB}


def bench_train(model: torch.nn.Module, size: int, batch: int, warmup: int, steps: int, dev: torch.device, base_bytes: int = 0) -> dict:
    """Forward + backward + AdamW, AMP, đầu vào ngẫu nhiên; loss giả = mean(output). Không phải loss spatial embedding thật."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = GradScaler()
    x = torch.randn(batch, 3, size, size, device=dev)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(x).float().mean()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize(dev)
    times = []
    for _ in range(steps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        step()
        e.record()
        torch.cuda.synchronize(dev)
        times.append(s.elapsed_time(e))
    del opt, scaler
    return {"ms_step": statistics.median(times), "peak_gib": (torch.cuda.max_memory_allocated(dev) - base_bytes) / GIB}


def measure(arch: str, sizes: list[int], args: argparse.Namespace, dev: torch.device) -> dict:
    torch.manual_seed(0)
    gc.collect()
    torch.cuda.empty_cache()
    base_bytes = torch.cuda.memory_allocated(dev)        # bộ nhớ còn sót từ model trước: trừ khỏi VRAM đỉnh để mỗi arch được đo riêng
    cfg = ArchConfig(arch=arch)
    model = build_model(cfg).to(dev)
    row: dict = {"arch": arch, "params_m": count_params(model), "depths": cfg.depths, "by_size": {}}
    for size in sizes:
        r = count_gmacs(model, size, dev)
        r["amp"] = bench_infer(model, size, 1, True, args.warmup, args.iters, dev, base_bytes)
        r["fp32"] = bench_infer(model, size, 1, False, args.warmup, args.iters, dev, base_bytes)
        r["amp_batch"] = bench_infer(model, size, args.batch, True, args.warmup, args.iters, dev, base_bytes)
        row["by_size"][size] = r
        print(f"  {arch:9s} {size}² | {row['params_m']:.2f} M | {r['gmacs']:.2f} GMACs (scan {r['gmacs_scan']:.2f}) | "
              f"bs1 AMP {r['amp']['ms_per_img']:.1f} ms, fp32 {r['fp32']['ms_per_img']:.1f} ms | "
              f"bs{args.batch} AMP {r['amp_batch']['img_per_s']:.0f} img/s, {r['amp_batch']['peak_gib']:.2f} GiB", flush=True)
    try:
        row["train"] = bench_train(model, args.train_size, args.train_batch, args.train_warmup, args.train_steps, dev, base_bytes)
        print(f"  {arch:9s} train {args.train_size}² bs{args.train_batch} AMP | {row['train']['ms_step']:.0f} ms/bước | {row['train']['peak_gib']:.2f} GiB", flush=True)
    except torch.cuda.OutOfMemoryError:
        row["train"] = None
        print(f"  {arch:9s} train: hết VRAM ở batch {args.train_batch}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  {arch:9s} bộ nhớ còn sót sau khi giải phóng: {(torch.cuda.memory_allocated(dev) - base_bytes) / GIB:.2f} GiB (đã trừ khỏi VRAM đỉnh)", flush=True)
    return row


def to_markdown(rows: list[dict], sizes: list[int], args: argparse.Namespace, meta: dict) -> str:
    base = next((r for r in rows if r["arch"] == "base"), None)
    L = [f"# Computation cost của các biến thể kiến trúc (đo {meta['date']})", "",
         f"- GPU: **{meta['gpu']}** · torch {meta['torch']} · Slurm job {meta['job']} · model khởi tạo ngẫu nhiên, đầu vào ngẫu nhiên.",
         f"- Độ trễ: trung vị của {args.iters} lần chạy sau {args.warmup} lần khởi động, đồng bộ GPU. Thông lượng ở batch {args.batch}.",
         "- **GMACs** = số phép nhân-cộng của một forward batch 1 (quy ước fvcore, thường được gọi là GFLOPs trong các bài báo); GFLOPs theo torch = 2 × GMACs.",
         "  Gồm conv/matmul/attention (FlopCounterMode) + phần quét `selective_scan` của Mamba (công thức của VMamba); không gồm phép từng phần tử.",
         f"- Bước train: batch {args.train_batch}, ảnh {args.train_size}², AMP, AdamW, loss giả; chỉ để so sánh các arch với nhau.", ""]
    for size in sizes:
        L += [f"## Ảnh {size}×{size}", "",
              f"| Model | Tham số (M) | so với baseline | GMACs | trong đó scan | GFLOPs (=2×MACs) | ms/ảnh bs1 AMP | ms/ảnh bs1 fp32 | ảnh/s bs{args.batch} AMP | VRAM infer bs{args.batch} (GiB) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            s = r["by_size"][size]
            d = f"{r['params_m'] - base['params_m']:+.2f}" if base else "-"
            L.append(f"| `{r['arch']}` | {r['params_m']:.2f} | {d} | {s['gmacs']:.2f} | {s['gmacs_scan']:.2f} | {2 * s['gmacs']:.2f} | "
                     f"{s['amp']['ms_per_img']:.1f} | {s['fp32']['ms_per_img']:.1f} | {s['amp_batch']['img_per_s']:.0f} | {s['amp_batch']['peak_gib']:.2f} |")
        L.append("")
    L += [f"## Bước train (ảnh {args.train_size}², batch {args.train_batch}, AMP)", "", "| Model | ms/bước | VRAM đỉnh (GiB) |", "|---|---|---|"]
    for r in rows:
        t = r["train"]
        L.append(f"| `{r['arch']}` | {t['ms_step']:.0f} | {t['peak_gib']:.2f} |" if t else f"| `{r['arch']}` | hết VRAM | - |")
    L += ["", "Ghi chú đọc số:", "- Số tham số của `base` phải bằng 27.43 M (bằng `test_arch.py` và bằng VM-UNet gốc); nếu khác thì có gì đó sai trong cách dựng model.",
          "- Chênh lệch độ trễ nhỏ hơn vài phần trăm là nhiễu đo; chỉ kết luận khi chênh rõ.",
          "- Các nghiên cứu khác (SOLOv2, Mask R-CNN...) cần đo lại bằng cùng GPU/batch/độ phân giải thì mới so được; số công bố trong bài báo dùng điều kiện khác.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--archs", nargs="+", default=list(ARCHS), choices=ARCHS)
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 512], help="độ phân giải đo GMACs/độ trễ (256 = lúc train, 512 = ảnh dày)")
    ap.add_argument("--batch", type=int, default=8, help="batch của phép đo thông lượng")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--train-size", type=int, default=256)
    ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--train-warmup", type=int, default=5)
    ap.add_argument("--train-steps", type=int, default=20)
    ap.add_argument("--out-dir", type=str, default=DEFAULT_OUT, help="nơi ghi computation_cost.md/.json")
    ap.add_argument("--smoke-test", action="store_true", help="chạy thử nhanh: chỉ `base`, 256², vài lần lặp, không ghi file")
    args = ap.parse_args()
    if args.smoke_test:
        args.archs, args.sizes, args.warmup, args.iters, args.train_warmup, args.train_steps = ["base"], [256], 2, 3, 1, 2

    if not torch.cuda.is_available():
        raise SystemExit("Cần GPU (chạy trong srun/sbatch với --gres=gpu:a100:1, xem CLAUDE.md §3.0).")
    if vm.selective_scan_fn is vm.selective_scan_ref:
        raise SystemExit("Kernel CUDA selective_scan của mamba_ssm không nạp được: VMamba đang dùng vòng lặp PyTorch, số đo vô nghĩa.")
    dev = torch.device(f"cuda:{args.gpu}" if args.gpu.isdigit() else "cuda")
    meta = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__,
            "job": os.environ.get("SLURM_JOB_ID", "-")}
    print(f"GPU {meta['gpu']} | torch {meta['torch']} | archs {args.archs} | sizes {args.sizes}", flush=True)

    rows = [measure(a, args.sizes, args, dev) for a in args.archs]
    md = to_markdown(rows, args.sizes, args, meta)
    print("\n" + md)
    if not args.smoke_test:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "computation_cost.md").write_text(md, encoding="utf-8")
        (out / "computation_cost.json").write_text(json.dumps({"meta": meta, "args": vars(args), "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã ghi {out / 'computation_cost.md'} và .json")


if __name__ == "__main__":
    main()
