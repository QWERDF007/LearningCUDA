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
    str(file.parent / "sep_filter2d.cu")
]

extra_include_paths = [
    str(file.parent.parent.parent / "common")
]

lib = load(
    name="sep_filter2d_lib",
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

def get_sobel_kernel(ksize, dx, dy, normalize=False):
    kx, ky = cv2.getDerivKernels(dx, dy, ksize, normalize=normalize)
    return kx, ky

def get_laplacian_kernel(ksize):
    kx, ky = cv2.getDerivKernels(2, 0, ksize, normalize=False)
    return kx, ky

def get_scharr_kernel(dx, dy, normalize=False):
    assert (dx == 1 and dy == 0) or (dx == 0 and dy == 1), "Scharr 仅支持 dx+dy=1 的情况"
    if dx == 1:
        kx = np.array([-1, 0, 1], dtype=np.float32)
        ky = np.array([3, 10, 3], dtype=np.float32)
    else:
        kx = np.array([3, 10, 3], dtype=np.float32)
        ky = np.array([-1, 0, 1], dtype=np.float32)
    return kx, ky

def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    tmp0: torch.Tensor,
    tmp1: Optional[torch.Tensor],
    kx: torch.Tensor,
    ky: torch.Tensor,
    ksize: int,
    ksh: int,
    ksw: int,
    tag: str,
    out: torch.Tensor,
    dx: int = 1,
    dy: int = 0,
    is_sobel: bool = False,
    is_scharr: bool = False,
    warmup: int = 20,
    iters: int = 1000,
    show_all: bool = False,
):
    for _ in range(warmup):
        if tmp1 is None:
            perf_func(a, tmp0, kx, ky, out, ksh, ksw)
        else:
            perf_func(a, tmp0, tmp1, kx, ky, out, ksh, ksw)

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        if tmp1 is None:
            perf_func(a, tmp0, kx, ky, out, ksh, ksw)
        else:
            perf_func(a, tmp0, tmp1, kx, ky, out, ksh, ksw)

    torch.cuda.synchronize()
    end = time.time()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    a_np = a.cpu().numpy()
    if is_sobel:
        expected = cv2.Sobel(a_np, cv2.CV_16S, dx, dy, ksize=ksize)
    elif is_scharr:
        expected = cv2.Scharr(a_np, cv2.CV_16S, dx, dy)
    else:
        expected = cv2.Laplacian(a_np, cv2.CV_16S, ksize=ksize)

    out_np = out.cpu().numpy()
    mismatch_info = compute_accuracy_info(out_np, expected)
    print(f"{tag:>25}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")

    if show_all:
        print(out)

    return out, mean_time, tag

Hs = [4096]
Ws = [4096]
Ks = [1, 3, 5, 7]
Sizes = [(H, W, K) for H in Hs for W in Ws for K in Ks]

for H, W, K in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}, K={K}, ch=1")

    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    tmp0 = torch.zeros((H, W), dtype=torch.int32).cuda().contiguous()
    tmp1 = torch.zeros((H, W), dtype=torch.int32).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.int16).cuda().contiguous()

    kx, ky = get_sobel_kernel(K, 1, 0)
    kx = torch.from_numpy(kx.astype(np.int8)).cuda().contiguous()
    ky = torch.from_numpy(ky.astype(np.int8)).cuda().contiguous()
    run_benchmark(lib.sep_filter2D, a, tmp0, None, kx, ky, K, ky.numel(), kx.numel(), "sobel X", out, dx=1, dy=0, is_sobel=True)

    kx, ky = get_sobel_kernel(K, 0, 1)
    kx = torch.from_numpy(kx.astype(np.int8)).cuda().contiguous()
    ky = torch.from_numpy(ky.astype(np.int8)).cuda().contiguous()
    run_benchmark(lib.sep_filter2D, a, tmp0, None, kx, ky, K, ky.numel(), kx.numel(), "sobel Y", out, dx=0, dy=1, is_sobel=True)

    kx, ky = get_sobel_kernel(K, 1, 1)
    kx = torch.from_numpy(kx.astype(np.int8)).cuda().contiguous()
    ky = torch.from_numpy(ky.astype(np.int8)).cuda().contiguous()
    run_benchmark(lib.sep_filter2D, a, tmp0, None, kx, ky, K, ky.numel(), kx.numel(), "sobel XY", out, dx=1, dy=1, is_sobel=True)

    if K == 3:
        kx, ky = get_scharr_kernel(1, 0)
        kx = torch.from_numpy(kx.astype(np.int8)).cuda().contiguous()
        ky = torch.from_numpy(ky.astype(np.int8)).cuda().contiguous()
        run_benchmark(lib.sep_filter2D, a, tmp0, None, kx, ky, K, K, K, "scharr X", out, dx=1, dy=0, is_scharr=True)

        kx, ky = get_scharr_kernel(0, 1)
        kx = torch.from_numpy(kx.astype(np.int8)).cuda().contiguous()
        ky = torch.from_numpy(ky.astype(np.int8)).cuda().contiguous()
        run_benchmark(lib.sep_filter2D, a, tmp0, None, kx, ky, K, K, K, "scharr Y", out, dx=0, dy=1, is_scharr=True)

    if K > 3:
        kx, ky = get_laplacian_kernel(K)
        kx = torch.from_numpy(kx.astype(np.int8)).cuda().contiguous()
        ky = torch.from_numpy(ky.astype(np.int8)).cuda().contiguous()
        run_benchmark(lib.laplacian, a, tmp0, tmp1, kx, ky, K, K, K, "laplacian", out)

    print("-" * 85)
