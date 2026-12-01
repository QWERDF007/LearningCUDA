import time
from pathlib import Path
from typing import Optional

import cv2
import torch
from torch.utils.cpp_extension import load
import numpy as np

torch.set_grad_enabled(False)

file = Path(__file__)
import sys
sys.path.append(str(file.parent.parent.parent / "common"))
from helper import compute_accuracy_info

sources = [
    str(file.parent / "morphology.cu")
]

extra_include_paths = [
    str(file.parent.parent.parent / "common")
]

lib = load(
    name="morphology_lib",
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
    op,
    kernel,
    tag: str,
    out: torch.Tensor,
    tmp: Optional[torch.Tensor] = None,
    tmpT: Optional[torch.Tensor] = None,
    is_separable: bool = True,
    warmup: int = 20,
    iters: int = 1000,
):
    ksh, ksw = kernel.shape[:2]
    kernel_tensor = torch.from_numpy(kernel).cuda().contiguous()

    def invoke():
        if is_separable:
            perf_func(a, out, tmp, tmpT, ksh, ksw)
        else:
            perf_func(a, out, kernel_tensor, ksh, ksw)

    for _ in range(warmup):
        invoke()

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        invoke()

    torch.cuda.synchronize()
    end = time.time()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    expected = cv2.morphologyEx(a.cpu().numpy(), op, kernel, borderType=cv2.BORDER_CONSTANT)
    out_np = out.cpu().numpy()
    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"{tag}"
    print(f"{out_info:>25}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")
    return out, mean_time, tag

Hs = [4096]
Ws = [4096]
Ks = [11]

for H in Hs:
    for W in Ws:
        for K in Ks:
            print("-" * 85)
            print(" " * 40 + f"H={H}, W={W}, K={K}")
            rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (K, K))

            a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
            out = torch.zeros_like(a)
            tmp = torch.zeros_like(a)
            tmpT = torch.zeros_like(a)

            run_benchmark(lib.morphology_erode, a, cv2.MORPH_ERODE, rect_kernel, "MORPH_ERODE", out, tmp, tmpT)
            run_benchmark(lib.morphology_dilate, a, cv2.MORPH_DILATE, rect_kernel, "MORPH_DILATE", out, tmp, tmpT)
            run_benchmark(lib.morphology_open, a, cv2.MORPH_OPEN, rect_kernel, "MORPH_OPEN", out, tmp, tmpT)
            run_benchmark(lib.morphology_close, a, cv2.MORPH_CLOSE, rect_kernel, "MORPH_CLOSE", out, tmp, tmpT)
            run_benchmark(lib.morphology_tophat, a, cv2.MORPH_TOPHAT, rect_kernel, "MORPH_TOPHAT", out, tmp, tmpT)
            run_benchmark(lib.morphology_blackhat, a, cv2.MORPH_BLACKHAT, rect_kernel, "MORPH_BLACKHAT", out, tmp, tmpT)
            run_benchmark(lib.morphology_gradient, a, cv2.MORPH_GRADIENT, rect_kernel, "MORPH_GRADIENT", out, tmp, tmpT)

            hm_kernel = np.array([
                [0, 1, 0],
                [-1, 1, -1],
                [0, -1, 0],
            ], dtype=np.int8)
            print(hm_kernel)
            b = ((a > 128).to(torch.uint8) * 255).contiguous()
            run_benchmark(lib.morphology_hitmiss, b, cv2.MORPH_HITMISS, hm_kernel, "MORPH_HITMISS", out, is_separable=False)
