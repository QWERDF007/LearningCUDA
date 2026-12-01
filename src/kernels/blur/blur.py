import time
from pathlib import Path
from typing import Optional

import cv2
import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

file = Path(__file__)
import sys
sys.path.append(str(file.parent.parent.parent / "common"))
from helper import compute_accuracy_info

sources = [
    str(file.parent / "blur.cu")
]

extra_include_paths = [
    str(file.parent.parent.parent / "common")
]

lib = load(
    name="blur_lib",
    sources=sources,
    extra_include_paths=extra_include_paths,
    extra_cuda_cflags=[
        "-O3",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
    ],
    extra_cflags=["-std=c++17"],
)

def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    ksz: int,
    tag: str,
    out: torch.Tensor,
    tmp: torch.Tensor,
    warmup: int = 20,
    iters: int = 1000,
    show_all: bool = False,
):
    for _ in range(warmup):
        perf_func(a, ksz, out, tmp)

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        perf_func(a, ksz, out, tmp)

    torch.cuda.synchronize()
    end = time.time()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    expected = cv2.blur(a.cpu().numpy(), (ksz, ksz))
    out_np = out.cpu().numpy()
    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"out_{tag}"
    print(f"{out_info:>40}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")

    if show_all:
        print(out)

    return out, mean_time, tag

Hs = [1024, 2048, 4096]
Ws = [1024, 2048, 4096]
Ks = [3, 5, 7, 9, 15]
Sizes = [(H, W, ksz) for H in Hs for W in Ws for ksz in Ks]

for H, W, ksz in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}, ksz={ksz}, ch=1")

    a = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.float32).cuda().contiguous()
    tmp_f32 = torch.zeros((H, W), dtype=torch.float32).cuda().contiguous()
    run_benchmark(lib.blur_float, a, ksz, "f32_blur_sep", out, tmp_f32)

    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.uint8).cuda().contiguous()
    tmp_int32 = torch.zeros((H, W), dtype=torch.int32).cuda().contiguous()
    run_benchmark(lib.blur_uint8_t, a, ksz, "u8_blur_sep", out, tmp_int32)

    print(" " * 40 + f"H={H}, W={W}, ksz={ksz}, ch=3")

    a = torch.randn((H, W, 3), dtype=torch.float32).cuda().contiguous()
    out = torch.zeros((H, W, 3), dtype=torch.float32).cuda().contiguous()
    tmp_f32 = torch.zeros((H, W, 3), dtype=torch.float32).cuda().contiguous()
    run_benchmark(lib.blur_float, a, ksz, "f32_blur_sep", out, tmp_f32)

    a = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W, 3), dtype=torch.uint8).cuda().contiguous()
    tmp_int32 = torch.zeros((H, W, 3), dtype=torch.int32).cuda().contiguous()
    run_benchmark(lib.blur_uint8_t, a, ksz, "u8_blur_sep", out, tmp_int32)
