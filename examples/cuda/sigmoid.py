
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

lib = load_cuda_op("sigmoid", "sigmoid.cu", "sigmoid_lib")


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

    expected = torch.sigmoid(a).cpu().numpy()
    out_np = out.cpu().numpy()

    mismatch_info = compute_accuracy_info(out_np, expected)
    
    out_info = f"out_{tag}" 
    
    print(f"{out_info:>18}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")
    
    if show_all:
        print(out)
    
    return out, mean_time

Hs = [1024, 2048, 4096]
Ws = [1024, 2048, 4096]
Sizes = [(H, W) for H in Hs for W in Ws]

for H, W in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}")

    a = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
    out = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
    
    run_benchmark(lib.sigmoid_f32x4, a, "f32x4", out)

    print("-" * 85)

    a = a.half().contiguous()
    out = out.half().contiguous()

    run_benchmark(lib.sigmoid_f16x2, a, "f16x2", out)

    print("-" * 85)
    