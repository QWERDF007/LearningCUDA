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
    str(file.parent / "edge_detect.cu")
]

extra_include_paths = [
    str(file.parent.parent.parent / "common")
]

lib = load(
    name="edge_detect_lib",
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
    return np.outer(ky, kx)

def get_scharr_kernel(dx, dy, normalize=False):
    assert (dx == 1 and dy == 0) or (dx == 0 and dy == 1), "Scharr 仅支持 dx+dy=1 的情况"
    if dx == 1:
        kx = np.array([-1, 0, 1], dtype=np.float32)
        ky = np.array([3, 10, 3], dtype=np.float32)
    else:
        kx = np.array([3, 10, 3], dtype=np.float32)
        ky = np.array([-1, 0, 1], dtype=np.float32)
    kernel = np.outer(ky, kx)
    if normalize:
        kernel = kernel / 32.0
    return kernel

def get_laplacian_kernel(ksize):
    if ksize == 1:
        return np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    elif ksize == 3:
        return np.array([[2, 0, 2], [0, -8, 0], [2, 0, 2]], dtype=np.float32)
    else:
        raise ValueError("Only ksize 1 and 3 supported for Laplacian kernel matrix")

def get_gaussian_sigma(kernel_size):
    return 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8

def compute_gaussian_ufixed_kernel1d(kernel_size, sigma=None):
    if sigma is None:
        sigma = get_gaussian_sigma(kernel_size)
    k = cv2.getGaussianKernel(kernel_size, sigma, ktype=cv2.CV_64F).reshape(-1)
    ki = np.rint(k * 256.0).astype(np.int16)
    ki[kernel_size // 2] += 256 - int(ki.sum())
    return torch.from_numpy(ki).cuda().contiguous(), (sigma, sigma)

def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    kernel: torch.Tensor,
    dx: int,
    dy: int,
    ksize: int,
    ksh: int,
    ksw: int,
    tag: str,
    out: torch.Tensor,
    tmp_u8: Optional[torch.Tensor] = None,
    tmp_i32: Optional[torch.Tensor] = None,
    gauss_w1d: Optional[torch.Tensor] = None,
    sigma=None,
    warmup: int = 20,
    iters: int = 1000,
    is_scharr: bool = False,
    is_laplacian: bool = False,
    is_gaussian: bool = False,
    show_all: bool = False,
):
    if is_gaussian:
        for _ in range(warmup):
            perf_func(a, out, tmp_u8, tmp_i32, gauss_w1d, kernel, ksh, ksw)
    else:
        for _ in range(warmup):
            perf_func(a, out, kernel, ksh, ksw)

    torch.cuda.synchronize()
    start = time.time()

    if is_gaussian:
        for _ in range(iters):
            perf_func(a, out, tmp_u8, tmp_i32, gauss_w1d, kernel, ksh, ksw)
    else:
        for _ in range(iters):
            perf_func(a, out, kernel, ksh, ksw)

    torch.cuda.synchronize()
    end = time.time()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    a_np = a.cpu().numpy()
    out_np = out.cpu().numpy()

    if is_scharr:
        expected = cv2.Scharr(a_np, cv2.CV_16SC1, dx, dy, scale=1, delta=0)
    elif is_laplacian:
        expected = cv2.Laplacian(a_np, cv2.CV_16SC1, ksize=ksize, scale=1, delta=0, borderType=cv2.BORDER_REFLECT_101)
    elif is_gaussian:
        sigma_x, sigma_y = sigma
        expected = cv2.GaussianBlur(a_np, (ksize, ksize), sigmaX=sigma_x, sigmaY=sigma_y)
        expected = cv2.Laplacian(expected, cv2.CV_16SC1, ksize=ksize, scale=1, delta=0, borderType=cv2.BORDER_REFLECT_101)
    else:
        expected = cv2.Sobel(a_np, cv2.CV_16SC1, dx, dy, ksize=ksize, scale=1, delta=0)
    expected = cv2.convertScaleAbs(expected)

    mismatch_info = compute_accuracy_info(out_np, expected)
    print(f"{tag:>25}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")

    if show_all:
        print(out)

    return out, mean_time, tag

Hs = [1024]
Ws = [1024]
Ks = [1, 3, 5, 7]
Sizes = [(H, W, K) for H in Hs for W in Ws for K in Ks]

for H, W, K in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}, K={K}, ch=1")

    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.uint8).cuda().contiguous()

    sobel_kernel_x = torch.from_numpy(get_sobel_kernel(K, 1, 0).astype(np.int8)).cuda().contiguous()
    sobel_kernel_y = torch.from_numpy(get_sobel_kernel(K, 0, 1).astype(np.int8)).cuda().contiguous()
    sobel_kernel_xy = torch.from_numpy(get_sobel_kernel(K, 1, 1).astype(np.int8)).cuda().contiguous()

    run_benchmark(lib.sobel, a, sobel_kernel_x, 1, 0, K, sobel_kernel_x.shape[0], sobel_kernel_x.shape[1], "sobel x", out)
    run_benchmark(lib.sobel, a, sobel_kernel_y, 0, 1, K, sobel_kernel_y.shape[0], sobel_kernel_y.shape[1], "sobel y", out)
    run_benchmark(lib.sobel, a, sobel_kernel_xy, 1, 1, K, sobel_kernel_xy.shape[0], sobel_kernel_xy.shape[1], "sobel xy", out)

    if K == 3:
        scharr_kernel_x = torch.from_numpy(get_scharr_kernel(1, 0).astype(np.int8)).cuda().contiguous()
        scharr_kernel_y = torch.from_numpy(get_scharr_kernel(0, 1).astype(np.int8)).cuda().contiguous()
        run_benchmark(lib.scharr, a, scharr_kernel_x, 1, 0, 3, 3, 3, "scharr x", out, is_scharr=True)
        run_benchmark(lib.scharr, a, scharr_kernel_y, 0, 1, 3, 3, 3, "scharr y", out, is_scharr=True)

    if K <= 3:
        laplacian_kernel = torch.from_numpy(get_laplacian_kernel(K).astype(np.int8)).cuda().contiguous()
        run_benchmark(lib.laplacian, a, laplacian_kernel, 0, 0, K, 3, 3, "laplacian", out, is_laplacian=True)

        gauss_w1d, sigma = compute_gaussian_ufixed_kernel1d(K)
        tmp_u8 = torch.zeros((H, W), dtype=torch.uint8).cuda().contiguous()
        tmp_i32 = torch.zeros((H, W), dtype=torch.int32).cuda().contiguous()
        run_benchmark(
            lib.gaussian_laplacian, a, laplacian_kernel, 0, 0, K, 3, 3, "gaussian_laplacian", out,
            tmp_u8=tmp_u8, tmp_i32=tmp_i32, gauss_w1d=gauss_w1d, sigma=sigma, is_gaussian=True
        )
