import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_utils  # noqa: F401, E402

import tilelang
import tilelang.language as T


@tilelang.jit
def reduce_tl_v2_2stage_dyn(grid_x: int = 328, tile_M: int = 2048, threads: int = 256):
    """Single-compile dynamic-N vectorized float64 reduction stage1 (unguarded fast path -> float4 loads)."""
    N = T.dynamic("N")

    @T.prim_func
    def main(
        A: T.Tensor((N,), "float32"),
        Partials: T.Tensor((grid_x,), "float64"),
    ):
        with T.Kernel(grid_x, threads=threads) as bx:
            frag = T.alloc_fragment((tile_M,), "float64")
            partial = T.alloc_fragment((1,), "float64")
            T.fill(frag, 0.0)

            stride = grid_x * tile_M
            full_steps = N // stride
            for s in T.serial(full_steps):
                base = (s * grid_x + bx) * tile_M
                for i in T.Parallel(tile_M):
                    frag[i] += T.Cast("float64", A[base + i])

            tail_base = (full_steps * grid_x + bx) * tile_M
            if tail_base < N:
                for i in T.Parallel(tile_M):
                    idx = tail_base + i
                    if idx < N:
                        frag[i] += T.Cast("float64", A[idx])

            T.reduce_sum(frag, partial, dim=0)
            Partials[bx] = partial[0]

    return main


@tilelang.jit
def reduce_tl_v2_stage2_to_f32(M: int = 328, pad_M: int = 512):
    """Stage 2 tree reduce using float64 Partials -> scalar float32 Out."""
    @T.prim_func
    def main(
        Partials: T.Tensor((M,), "float64"),
        Out: T.Tensor((1, 1), "float32"),
    ):
        with T.Kernel(1, threads=256) as bx:
            frag = T.alloc_fragment((pad_M,), "float64")
            res = T.alloc_fragment((1,), "float64")
            for i in T.Parallel(pad_M):
                frag[i] = T.if_then_else(i < M, Partials[i], T.float64(0.0))
            T.reduce_sum(frag, res, dim=0)
            Out[0, 0] = T.Cast("float32", res[0])

    return main


@tilelang.jit
def reduce_tl_v2_warp_atomic_dyn(grid_x: int = 328, tile_M: int = 1024, threads: int = 256):
    """Single-stage dynamic-N reduction: float64 tree reduce + T.atomic_add into float64 scalar."""
    N = T.dynamic("N")

    @T.prim_func
    def main(
        A: T.Tensor((N,), "float32"),
        Out64: T.Tensor((1,), "float64"),
    ):
        with T.Kernel(grid_x, threads=threads) as bx:
            frag = T.alloc_fragment((tile_M,), "float64")
            partial = T.alloc_fragment((1,), "float64")
            T.fill(frag, 0.0)

            stride = grid_x * tile_M
            full_steps = N // stride
            for s in T.serial(full_steps):
                base = (s * grid_x + bx) * tile_M
                for i in T.Parallel(tile_M):
                    frag[i] += T.Cast("float64", A[base + i])

            tail_base = (full_steps * grid_x + bx) * tile_M
            if tail_base < N:
                for i in T.Parallel(tile_M):
                    idx = tail_base + i
                    if idx < N:
                        frag[i] += T.Cast("float64", A[idx])

            T.reduce_sum(frag, partial, dim=0)
            for tid in T.Parallel(threads):
                if tid == 0:
                    T.atomic_add(Out64[0], partial[0])

    return main
