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

def get_gaussian_sigma(kernel_size):
    return 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8

def _resolve_ksize_sigma(kernel_size, sigma=None):
    if isinstance(kernel_size, (tuple, list)):
        ksize_x, ksize_y = kernel_size
    else:
        ksize_x = ksize_y = kernel_size

    if sigma is None:
        sigma_x = get_gaussian_sigma(ksize_x)
        sigma_y = get_gaussian_sigma(ksize_y)
    elif isinstance(sigma, (tuple, list)):
        sigma_x, sigma_y = sigma
    else:
        sigma_x = sigma_y = sigma
    return ksize_x, ksize_y, sigma_x, sigma_y

def compute_gaussian_kernel1d_float(kernel_size, sigma=None):
    ksize_x, ksize_y, sigma_x, sigma_y = _resolve_ksize_sigma(kernel_size, sigma)
    kx = cv2.getGaussianKernel(ksize_x, sigma_x, ktype=cv2.CV_64F).astype(np.float32).reshape(-1)
    ky = cv2.getGaussianKernel(ksize_y, sigma_y, ktype=cv2.CV_64F).astype(np.float32).reshape(-1)
    return torch.from_numpy(kx).cuda().contiguous(), torch.from_numpy(ky).cuda().contiguous(), sigma_x, sigma_y

def compute_gaussian_kernel1d_double(kernel_size, sigma=None):
    ksize_x, ksize_y, sigma_x, sigma_y = _resolve_ksize_sigma(kernel_size, sigma)
    kx = cv2.getGaussianKernel(ksize_x, sigma_x, ktype=cv2.CV_64F).reshape(-1)
    ky = cv2.getGaussianKernel(ksize_y, sigma_y, ktype=cv2.CV_64F).reshape(-1)
    return torch.from_numpy(kx).cuda().contiguous(), torch.from_numpy(ky).cuda().contiguous(), sigma_x, sigma_y

def compute_gaussian_kernel1d_ufixed(kernel_size, sigma=None):
    ksize_x, ksize_y, sigma_x, sigma_y = _resolve_ksize_sigma(kernel_size, sigma)
    kx = cv2.getGaussianKernel(ksize_x, sigma_x, ktype=cv2.CV_64F).reshape(-1)
    ky = cv2.getGaussianKernel(ksize_y, sigma_y, ktype=cv2.CV_64F).reshape(-1)
    kix = np.rint(kx * 256.0).astype(np.int16)
    kiy = np.rint(ky * 256.0).astype(np.int16)
    kix[ksize_x // 2] += 256 - int(kix.sum())
    kiy[ksize_y // 2] += 256 - int(kiy.sum())
    return torch.from_numpy(kix).cuda().contiguous(), torch.from_numpy(kiy).cuda().contiguous(), sigma_x, sigma_y

sources = [
    str(file.parent / "gaussian_blur.cu")
]

extra_include_paths = [
    str(file.parent.parent.parent / "common")
]

lib = load(
    name="gaussian_blur_lib",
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
    kernel_size: tuple,
    sigma: tuple,
    tag: str,
    out: torch.Tensor,
    tmp: torch.Tensor,
    weights_sep: tuple,
    warmup: int = 20,
    iters: int = 1000,
    show_all: bool = False,
):
    ksz_h, ksz_w = kernel_size
    sigma_x, sigma_y = sigma
    wx, wy = weights_sep

    for _ in range(warmup):
        perf_func(a, tmp, out, wx, wy, ksz_h, ksz_w)

    torch.cuda.synchronize()
    start = time.time()

    for _ in range(iters):
        perf_func(a, tmp, out, wx, wy, ksz_h, ksz_w)

    torch.cuda.synchronize()
    end = time.time()

    total_time = (end - start) * 1000
    mean_time = total_time / iters

    expected = cv2.GaussianBlur(a.cpu().numpy(), (ksz_w, ksz_h), sigmaX=sigma_x, sigmaY=sigma_y)
    out_np = out.cpu().numpy()
    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"out_{tag}"
    print(f"{out_info:>40}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")

    if show_all:
        print(out)

    return out, mean_time, tag

Hs = [1024, 2048]
Ws = [1024, 2048]
Ks = [3, 5, 7, 9, 15]
Sizes = [(H, W, (ksz, ksz), None) for H in Hs for W in Ws for ksz in Ks]

for H, W, ksz, sigma in Sizes:
    print("-" * 85)
    wx_f, wy_f, sx, sy = compute_gaussian_kernel1d_float(ksz, sigma)
    wx_d, wy_d, _, _ = compute_gaussian_kernel1d_double(ksz, sigma)
    wx_i, wy_i, _, _ = compute_gaussian_kernel1d_ufixed(ksz, sigma)
    sigma_val = [sx, sy]

    print(" " * 40 + f"H={H}, W={W}, ksz={ksz}, sigma={sigma_val}, ch=1")

    a = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.float32).cuda().contiguous()
    tmp = torch.zeros_like(out)
    run_benchmark(lib.gaussian_blur_float, a, ksz, sigma_val, "f32_gaussian_blur_sep", out, tmp, (wx_f, wy_f))

    wx_u8, wy_u8 = (wx_i, wy_i) if max(ksz) <= 9 else (wx_d, wy_d)
    tmp_u8_dtype = torch.int32 if max(ksz) <= 9 else torch.float64

    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W), dtype=torch.uint8).cuda().contiguous()
    tmp = torch.zeros((H, W), dtype=tmp_u8_dtype).cuda().contiguous()
    run_benchmark(lib.gaussian_blur_uint8_t, a, ksz, sigma_val, "u8_gaussian_blur_sep", out, tmp, (wx_u8, wy_u8))

    print(" " * 40 + f"H={H}, W={W}, ksz={ksz}, sigma={sigma_val}, ch=3")

    a = torch.randn((H, W, 3), dtype=torch.float32).cuda().contiguous()
    out = torch.zeros((H, W, 3), dtype=torch.float32).cuda().contiguous()
    tmp = torch.zeros_like(out)
    run_benchmark(lib.gaussian_blur_float, a, ksz, sigma_val, "f32_gaussian_blur_sep", out, tmp, (wx_f, wy_f))

    a = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H, W, 3), dtype=torch.uint8).cuda().contiguous()
    tmp = torch.zeros((H, W, 3), dtype=tmp_u8_dtype).cuda().contiguous()
    run_benchmark(lib.gaussian_blur_uint8_t, a, ksz, sigma_val, "u8_gaussian_blur_sep", out, tmp, (wx_u8, wy_u8))
