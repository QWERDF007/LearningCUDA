
import time
from pathlib import Path
from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F

import numpy as np

torch.set_grad_enabled(False)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "common"))
from helper import compute_accuracy_info, load_cuda_op

lib = load_cuda_op("mat-transpose", "mat_transpose.cu", "mat_transpose_lib")


def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    tag: str,
    out: Optional[torch.Tensor] = None,
    warmup: int = 20,
    iters: int = 1000,
    show_all: bool = False,
):
    """
    性能基准测试函数
    用于测量CUDA核函数的执行时间性能
    """
    # warmup
    if out is not None:
        out.zero_()
        for i in range(warmup):
            _ = perf_func(a, out)
    else:
        for i in range(warmup):
            _ = perf_func(a)
    
    torch.cuda.synchronize()
    
    start = time.time()
    
    if out is not None:
        for i in range(iters):
            perf_func(a, out)
    else:
        for i in range(iters):
            out = perf_func(a)
    
    torch.cuda.synchronize()
    
    end = time.time()
    
    total_time = (end - start) * 1000 
    mean_time = total_time / iters 

    expected = a.T.cpu().numpy()
    out_np = out.cpu().numpy()

    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"out_{tag}" 
    
    print(f"{out_info:>30}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")
    
    if show_all:
        print(out)
    
    return out, mean_time

Sizes = [(4096, 46000), (4091, 4093)]

for H, W in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}")

    a_f32 = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
    out_f32 = torch.zeros((W, H), dtype=torch.float32).cuda().contiguous()
    run_benchmark(lib.mat_transpose_float, a_f32, "f32_transpose", out_f32)

    a_u8 = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    out_u8 = torch.zeros((W, H), dtype=torch.uint8).cuda().contiguous()
    run_benchmark(lib.mat_transpose_uint8_t, a_u8, "u8_transpose", out_u8)

    print("-" * 85)
    