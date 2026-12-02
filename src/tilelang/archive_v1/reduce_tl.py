import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import bench_op, compute_accuracy_info, count_code_lines, load_cuda_baseline

import torch
import tilelang
import tilelang.language as T

torch.set_grad_enabled(False)


@tilelang.jit
def reduce_tl_stage1(N: int, grid_x: int = 1024, tile_M: int = 1024, threads: int = 256):
    """Grid-stride float64 reduction: accumulate in registers across steps, then single tree T.reduce_sum."""
    steps = (N + grid_x * tile_M - 1) // (grid_x * tile_M)

    @T.prim_func
    def main(
        A: T.Tensor((N,), "float32"),
        Partials: T.Tensor((grid_x,), "float64"),
    ):
        with T.Kernel(grid_x, threads=threads) as bx:
            frag = T.alloc_fragment((tile_M,), "float64")
            partial = T.alloc_fragment((1,), "float64")
            T.fill(frag, 0.0)
            for s in T.serial(steps):
                base = (s * grid_x + bx) * tile_M
                for i in T.Parallel(tile_M):
                    idx = base + i
                    if idx < N:
                        frag[i] += T.Cast("float64", A[idx])
            T.reduce_sum(frag, partial, dim=0)
            Partials[bx] = partial[0]

    return main


@tilelang.jit
def reduce_tl_stage2(M: int = 1024):
    @T.prim_func
    def main(
        Partials: T.Tensor((M,), "float64"),
        Out: T.Tensor((1, 1), "float32"),
    ):
        with T.Kernel(1, threads=256) as bx:
            frag = T.alloc_fragment((M,), "float64")
            res = T.alloc_fragment((1,), "float64")
            for i in T.Parallel(M):
                frag[i] = Partials[i]
            T.reduce_sum(frag, res, dim=0)
            Out[0, 0] = T.Cast("float32", res[0])

    return main


def main():
    cuda_lib = load_cuda_baseline("reduce", "reduce.cu", "reduce_cuda_base")
    cuda_loc = count_code_lines(Path(__file__).resolve().parents[2] / "cuda" / "reduce" / "reduce.cu")
    print(f"[INFO] Native CUDA LoC: {cuda_loc} | TileLang Pilot LoC: {count_code_lines(Path(__file__))}")

    grid_x = 1024
    partials = torch.empty((grid_x,), dtype=torch.float64, device="cuda")
    out_tl = torch.empty((1, 1), dtype=torch.float32, device="cuda")
    k2 = reduce_tl_stage2(grid_x)

    for H, W in [(1024, 4096), (4096, 4096), (40961, 4096)]:
        N = H * W
        print("-" * 85)
        print(f"reduce Pilot: H={H}, W={W} (N={N})")

        t0 = time.perf_counter()
        k1 = reduce_tl_stage1(N, grid_x=grid_x, tile_M=1024, threads=256)
        jit_s = time.perf_counter() - t0
        if H == 1024:
            print(f"[JIT] TileLang compile stage1: {jit_s:.3f}s")

        a = torch.randn((H, W), dtype=torch.float32, device="cuda")
        a_flat = a.view(-1)
        expected = float(a.cpu().numpy().sum())

        def tl_reduce(x_flat):
            k1(x_flat, partials)
            k2(partials, out_tl)
            return out_tl

        iters = 200 if H > 10000 else 500
        out_cuda, ms_cuda = bench_op(cuda_lib.reduce_sum, a, warmup=20, iters=iters)
        acc_cuda = compute_accuracy_info(out_cuda.cpu().numpy()[0, 0], expected)

        _, ms_tl = bench_op(tl_reduce, a_flat, warmup=20, iters=iters)
        acc_tl = compute_accuracy_info(out_tl.cpu().numpy()[0, 0], expected)

        print(f"  CUDA: {ms_cuda:.4f}ms ({acc_cuda}) | TL-Py: {ms_tl:.4f}ms ({acc_tl}) | Ratio CUDA/TL={ms_cuda/ms_tl:.2f}x")


if __name__ == "__main__":
    main()
