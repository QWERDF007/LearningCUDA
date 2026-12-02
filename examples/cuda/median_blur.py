import time
from pathlib import Path
from typing import Optional

import cv2
import torch

torch.set_grad_enabled(False)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "common"))
from helper import compute_accuracy_info, load_cuda_op

lib = load_cuda_op("median-blur", "median_blur.cu", "median_blur_lib")

def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    ksz: int,
    tag: str,
    out: torch.Tensor,
    warmup: int = 20,
    iters: int = 1000,
    show_all: bool = False,
):
    for _ in range(warmup):
        perf_func(a, out, ksz)

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        perf_func(a, out, ksz)

    torch.cuda.synchronize()
    end = time.time()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    expected = cv2.medianBlur(a.cpu().numpy(), ksz)
    out_np = out.cpu().numpy()
    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"out_{tag}"
    print(f"{out_info:>40}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")

    if show_all:
        print(out)

    return out, mean_time, tag

Hs = [1024]
Ws = [1024]
Ks = [3, 5, 7, 9, 15]
Sizes = [(H, W, ksz) for H in Hs for W in Ws for ksz in Ks]

for H, W, ksz in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}, ksz={ksz}, ch=1")

    if ksz < 7:
        a = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
        out = torch.zeros((H, W), dtype=torch.float32).cuda().contiguous()
        run_benchmark(lib.median_blur, a, ksz, "f32_median_blur", out)

    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.uint8).cuda().contiguous()
    run_benchmark(lib.median_blur, a, ksz, "u8_median_blur", out)

    print(" " * 40 + f"H={H}, W={W}, ksz={ksz}, ch=3")

    if ksz < 7:
        a = torch.randn((H, W, 3), dtype=torch.float32).cuda().contiguous()
        out = torch.zeros((H, W, 3), dtype=torch.float32).cuda().contiguous()
        run_benchmark(lib.median_blur, a, ksz, "f32_median_blur", out)

    a = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W, 3), dtype=torch.uint8).cuda().contiguous()
    run_benchmark(lib.median_blur, a, ksz, "u8_median_blur", out)
