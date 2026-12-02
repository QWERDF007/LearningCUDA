import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_utils  # noqa: F401, E402  (sets CUDA 12.0 + GCC 11 env cleanly before tilelang)

import tilelang
import tilelang.language as T


def get_transpose_configs():
    return [
        {"block_M": 32, "block_N": 32, "threads": 256, "panel": 0},
        {"block_M": 32, "block_N": 32, "threads": 256, "panel": 8},
        {"block_M": 32, "block_N": 64, "threads": 128, "panel": 0},
        {"block_M": 32, "block_N": 64, "threads": 128, "panel": 8},
        {"block_M": 64, "block_N": 32, "threads": 128, "panel": 8},
        {"block_M": 64, "block_N": 64, "threads": 256, "panel": 8},
    ]


@tilelang.jit
def transpose_tl_v2_kernel(
    H: int, W: int, dtype: str = "float32", block_M: int = 32, block_N: int = 64, threads: int = 128, panel: int = 8
):
    """Optimized TileLang transpose using T.transpose(s_in, s_out) + vectorized T.copy + T.use_swizzle."""
    @T.prim_func
    def main(
        A: T.Tensor((H, W), dtype),
        B: T.Tensor((W, H), dtype),
    ):
        with T.Kernel(T.ceildiv(W, block_N), T.ceildiv(H, block_M), threads=threads) as (bx, by):
            if panel > 0:
                T.use_swizzle(panel_size=panel, order="row")
            s_in = T.alloc_shared((block_M, block_N), dtype)
            s_out = T.alloc_shared((block_N, block_M), dtype)
            T.copy(A[by * block_M, bx * block_N], s_in)
            T.transpose(s_in, s_out)
            T.copy(s_out, B[bx * block_N, by * block_M])

    return main


@tilelang.jit
def transpose_tl_dynamic_kernel(dtype: str = "float32", block_M: int = 32, block_N: int = 64, threads: int = 128):
    """Single compiled kernel supporting arbitrary runtime (H, W) via T.dynamic."""
    H = T.dynamic("H")
    W = T.dynamic("W")

    @T.prim_func
    def main(
        A: T.Tensor((H, W), dtype),
        B: T.Tensor((W, H), dtype),
    ):
        with T.Kernel(T.ceildiv(W, block_N), T.ceildiv(H, block_M), threads=threads) as (bx, by):
            T.use_swizzle(panel_size=8, order="row")
            s_in = T.alloc_shared((block_M, block_N), dtype)
            s_out = T.alloc_shared((block_N, block_M), dtype)
            T.copy(A[by * block_M, bx * block_N], s_in)
            T.transpose(s_in, s_out)
            T.copy(s_out, B[bx * block_N, by * block_M])

    return main


def autotune_transpose(a, b, dtype: str):
    H, W = a.shape
    best_cfg, best_ms, best_k = None, float("inf"), None
    for cfg in get_transpose_configs():
        try:
            k = transpose_tl_v2_kernel(H, W, dtype=dtype, **cfg)
            _, ms = bench_utils.bench_op(k, a, b, warmup=10, iters=60)
            if ms < best_ms:
                best_ms, best_cfg, best_k = ms, cfg, k
        except Exception:
            continue
    return best_k, best_cfg, best_ms
