import time
from pathlib import Path

import cv2
import torch

torch.set_grad_enabled(False)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "common"))
from helper import compute_accuracy_info, load_cuda_op

lib = load_cuda_op("img-resize", "img_resize.cu", "img_resize_lib")

HS = [100, 10]
WS = [10, 100]
SCALES = [0.3, 1.3, 1.8]
SIZES = [(h, w, s) for h in HS for w in WS for s in SCALES]

def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    dH: int,
    dW: int,
    tag: str,
    interpolation=cv2.INTER_LINEAR,
    warmup: int = 20,
    iters: int = 1000,
    show_all: bool = False,
):
    for _ in range(warmup):
        out = perf_func(a, dH, dW)

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(iters):
        out = perf_func(a, dH, dW)

    torch.cuda.synchronize()
    end = time.perf_counter()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    expected = cv2.resize(a.cpu().numpy(), (dW, dH), interpolation=interpolation)
    out_np = out.cpu().numpy()
    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"out_{tag}"
    print(f"{out_info:>40}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")

    if show_all:
        print(out)

    return out, mean_time, tag

for H, W, S in SIZES:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}, S={S}")
    print("-" * 85)
    dH = max(1, int(H * S))
    dW = max(1, int(W * S))

    for ch in (1, 3):
        print(" " * 40 + f"dH={dH}, dW={dW}, ch={ch}")
        print("-" * 85)
        shape = (H, W) if ch == 1 else (H, W, ch)

        a_f32 = torch.randn(shape, dtype=torch.float32).cuda().contiguous()
        run_benchmark(lib.resize_bilinear_f32, a_f32, dH, dW, "f32_bilinear", interpolation=cv2.INTER_LINEAR)
        run_benchmark(lib.resize_nearest_f32, a_f32, dH, dW, "f32_nearest", interpolation=cv2.INTER_NEAREST)
        run_benchmark(lib.resize_bicubic_f32, a_f32, dH, dW, "f32_bicubic", interpolation=cv2.INTER_CUBIC)
        run_benchmark(lib.resize_lanczos_f32, a_f32, dH, dW, "f32_lanczos", interpolation=cv2.INTER_LANCZOS4)
        run_benchmark(lib.resize_area_f32, a_f32, dH, dW, "f32_area", interpolation=cv2.INTER_AREA)

        a_u8 = torch.randint(0, 256, shape, dtype=torch.uint8).cuda().contiguous()
        run_benchmark(lib.resize_bilinear_u8, a_u8, dH, dW, "u8_bilinear", interpolation=cv2.INTER_LINEAR)
        run_benchmark(lib.resize_nearest_u8, a_u8, dH, dW, "u8_nearest", interpolation=cv2.INTER_NEAREST)
        run_benchmark(lib.resize_bicubic_u8, a_u8, dH, dW, "u8_bicubic", interpolation=cv2.INTER_CUBIC)
        run_benchmark(lib.resize_lanczos_u8, a_u8, dH, dW, "u8_lanczos", interpolation=cv2.INTER_LANCZOS4)
        run_benchmark(lib.resize_area_u8, a_u8, dH, dW, "u8_area", interpolation=cv2.INTER_AREA)
        run_benchmark(lib.resize_nearest_exact_u8, a_u8, dH, dW, "u8_nearest_exact", interpolation=cv2.INTER_NEAREST_EXACT)
        run_benchmark(lib.resize_bilinear_exact_u8, a_u8, dH, dW, "u8_bilinear_exact", interpolation=cv2.INTER_LINEAR_EXACT)
