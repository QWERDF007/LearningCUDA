
import time
import re
from pathlib import Path
from functools import partial
from typing import Optional
from collections import defaultdict

import cv2

import torch
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt

torch.set_grad_enabled(False)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "common"))
from helper import compute_accuracy_info, load_cuda_op

lib = load_cuda_op("integral", "integral.cu", "integral_lib")


def run_benchmark(
    perf_func: callable,
    a: torch.Tensor,
    tag: str,
    out: Optional[torch.Tensor] = None,
    warmup: int = 20,
    iters: int = 100,
    show_all: bool = False,
):
    """
    性能基准测试函数
    用于测量CUDA核函数的执行时间性能
    """
    # warmup
    for i in range(warmup):
        perf_func(a, out)
    
    torch.cuda.synchronize()
    
    start = time.time()
    
    
    for i in range(iters):
        perf_func(a, out)
    
    torch.cuda.synchronize()
    
    end = time.time()
    
    total_time = (end - start) * 1000 
    mean_time = total_time / iters 
    
    expected = cv2.integral(a.cpu().numpy())
    out_np = out.cpu().numpy()
    
    mismatch_info = compute_accuracy_info(out_np, expected)

    out_info = f"out_{tag}" 
    
    print(f"{out_info:>40}: {mismatch_info}, iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")
    
    if show_all:
        print(out)
    
    return out, mean_time, tag

Hs = [1024, 2048]
Ws = [1024, 2048]

Sizes = [(H, W) for H in Hs for W in Ws]

for H, W in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}, ch=1")

    a = torch.randn((H, W), dtype=torch.float32).cuda().contiguous()
    out = torch.zeros((H+1, W+1), dtype=torch.float32).cuda().contiguous()

    run_benchmark(lib.integral_f32, a, 'f32', out)

    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H+1, W+1), dtype=torch.uint32).cuda().contiguous()

    run_benchmark(lib.integral_u8, a, 'u8', out)

    print(" " * 40 + f"H={H}, W={W}, ch=3")

    a = torch.randn((H, W, 3), dtype=torch.float32).cuda().contiguous()
    out = torch.zeros((H+1, W+1, 3), dtype=torch.float32).cuda().contiguous()

    run_benchmark(lib.integral_f32, a, 'f32', out)

    a = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8).cuda().contiguous()
    out = torch.zeros((H+1, W+1, 3), dtype=torch.uint32).cuda().contiguous()

    run_benchmark(lib.integral_u8, a, 'u8', out)
