
import time
from pathlib import Path
from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F

import numpy as np

# 禁用梯度计算，因为我们只进行推理，不需要反向传播
torch.set_grad_enabled(False)

# 获取当前Python文件的路径对象
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "common"))
from helper import compute_accuracy_info, load_cuda_op

lib = load_cuda_op("histogram", "histogram.cu", "histogram_lib")


def run_benchmark(
    perf_func: callable,                 # 要测试的函数，可调用对象
    a: torch.Tensor,                     # 输入张量
    bins: int,                           # 直方图桶数, 测试结果用
    tag: str,                            # 测试标签，用于输出识别
    warmup: int = 20,                    # 预热次数，用于GPU预热和缓存优化
    iters: int = 1000,                   # 正式测试的迭代次数
    show_all: bool = False,              # 是否显示完整的输出张量
):
    """
    性能基准测试函数
    用于测量CUDA核函数的执行时间性能
    """
    # warmup
    for i in range(warmup):
        _ = perf_func(a)
    
    torch.cuda.synchronize()
    
    start = time.time()
    
    for i in range(iters):
        out = perf_func(a)
    
    torch.cuda.synchronize()
    
    end = time.time()
    
    total_time = (end - start) * 1000  # 总时间，转换为毫秒
    mean_time = total_time / iters  # 平均每次迭代的时间

    try:
        # 对于torch.histc的结果，需要特殊处理
        if "torch" in tag:
            # torch.histc使用的是[min, max)区间，与我们的实现一致
            if a.dtype == torch.uint8 or (hasattr(a, 'dtype') and a.dtype == torch.float32):
                # 获取原始uint8数据进行比较
                original_a = a if a.dtype == torch.uint8 else a.byte()
                expected = np.histogram(original_a.cpu().numpy(), bins=bins, range=(0, bins))[0]
            else:
                expected = np.histogram(a.cpu().numpy(), bins=bins, range=(0, bins))[0]
            # torch.histc返回float，需要转换为int进行比较
            np.testing.assert_array_equal(out.cpu().numpy().astype(int), expected)
        else:
            # 对于我们自定义的CUDA实现
            expected = np.histogram(a.cpu().numpy(), bins=bins, range=(0, bins))[0]
            np.testing.assert_array_equal(out.cpu().numpy(), expected)
        logic = True
    except Exception as e:
        logic = False
        print(f"Validation failed for {tag}: {e}")

    out_info = f"out_{tag}" 
    
    print(f"{out_info:>18}: ({logic}), iters: {iters}, time: {total_time:.4f}ms, avg: {mean_time:.4f}ms")
    
    if show_all:
        print(out)
    
    return out, mean_time

# 定义测试用的张量高度列表
Hs = [1024, 2048, 4096]
# 定义测试用的张量宽度列表  
Ws = [1024, 2048, 4096, 46000]
# 生成所有可能的(高度, 宽度)组合
Sizes = [(H, W) for H in Hs for W in Ws]

# 遍历所有尺寸组合进行性能测试
for H, W in Sizes:
    print("-" * 85)
    print(" " * 40 + f"H={H}, W={W}")

    bins = 256

    # 创建uint8类型的测试张量
    a = torch.randint(0, 256, (H, W), dtype=torch.uint8).cuda().contiguous()

    
    # 运行uint8类型的性能基准测试
    run_benchmark(lib.histogram_u8x4_warp, a, bins, "u8x4_warp")

    print("-" * 85)

    if W > 4096:
        continue

    # 创建int32类型的测试张量
    a = torch.randint(0, 1000, (H, W), dtype=torch.int32).cuda().contiguous()
    bins = a.max().item() + 1

    run_benchmark(lib.histogram_i32x4, a, bins, "i32x4")

    print("-" * 85)
    
    

    