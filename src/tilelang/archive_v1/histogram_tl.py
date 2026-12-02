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
def histogram_u8_tl(N: int, block_N: int = 1024, threads: int = 256):
    """Per-CTA shared-memory privatized histogram in TileLang."""
    @T.prim_func
    def main(
        Src: T.Tensor((N,), "uint8"),
        Out: T.Tensor((256,), "int32"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx:
            s_hist = T.alloc_shared((256,), "int32")
            for b in T.Parallel(256):
                s_hist[b] = 0
            for i in T.Parallel(block_N):
                idx = bx * block_N + i
                if idx < N:
                    T.atomic_add(s_hist[T.Cast("int32", Src[idx])], 1)
            for b in T.Parallel(256):
                v = s_hist[b]
                if v > 0:
                    T.atomic_add(Out[b], v)

    return main


def main():
    cuda_lib = load_cuda_baseline("histogram", "histogram.cu", "histogram_cuda_base")
    cuda_loc = count_code_lines(Path(__file__).resolve().parents[2] / "cuda" / "histogram" / "histogram.cu")
    print(f"[INFO] Native CUDA LoC: {cuda_loc} | TileLang Pilot LoC: {count_code_lines(Path(__file__))}")

    for H, W in [(1024, 1024), (4096, 4096)]:
        N = H * W
        print("-" * 85)
        print(f"histogram Pilot: H={H}, W={W} (N={N})")

        block_N = 4096
        t0 = time.perf_counter()
        hist_tl = histogram_u8_tl(N, block_N=block_N, threads=256)
        jit_s = time.perf_counter() - t0
        if H == 1024:
            print(f"[JIT] TileLang compile histogram_u8: {jit_s:.3f}s")
            print("[Generated CUDA kernel snippet]:")
            print(hist_tl.get_kernel_source()[:1000])

        a = torch.randint(0, 256, (N,), dtype=torch.uint8, device="cuda")
        expected = torch.bincount(a.to(torch.int64), minlength=256).cpu().numpy().astype("int32")

        iters = 300 if H <= 1024 else 200
        out_cu, ms_cu = bench_op(cuda_lib.histogram_u8x4_warp, a, warmup=20, iters=iters)
        acc_cu = compute_accuracy_info(out_cu.cpu().numpy(), expected)

        out_tl = torch.zeros((256,), dtype=torch.int32, device="cuda")

        def run_tl(x):
            out_tl.zero_()
            hist_tl(x, out_tl)
            return out_tl

        _, ms_tl = bench_op(run_tl, a, warmup=20, iters=iters)
        acc_tl = compute_accuracy_info(out_tl.cpu().numpy(), expected)
        print(f"   u8 | CUDA (warp-shared u8x4): {ms_cu:.4f}ms ({acc_cu}) | TL-Py (CTA-shared atomic): {ms_tl:.4f}ms ({acc_tl}) | CUDA/TL={ms_cu/ms_tl:.2f}x")


if __name__ == "__main__":
    main()
