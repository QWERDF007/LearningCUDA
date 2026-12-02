import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "tilelang"))
from bench_utils import bench_op, compute_accuracy_info, inspect_codegen, load_cuda_baseline
from histogram import histogram_u8_v2_warp_dyn_tl

import torch

torch.set_grad_enabled(False)


def main():
    cuda_lib = load_cuda_baseline("histogram", "histogram.cu", "histogram_cuda_py_base")

    grid_candidates = [82, 164, 246, 328, 492, 656]
    t0 = time.perf_counter()
    compiled = [(gx, histogram_u8_v2_warp_dyn_tl(grid_x=gx, threads=256)) for gx in grid_candidates]
    print(f"[Dynamic JIT] {len(grid_candidates)} persistent warp-hist kernels compiled in {time.perf_counter() - t0:.3f}s")
    inspect_codegen(compiled[3][1], "hist_warp_gx328")

    out_tl = torch.zeros((256,), dtype=torch.int32, device="cuda")

    for H, W in [(1024, 1024), (4096, 4096)]:
        N = H * W
        print("-" * 95)
        print(f"histogram TileLang-Python Example: H={H}, W={W} (N={N})")

        a = torch.randint(0, 256, (N,), dtype=torch.uint8, device="cuda")
        expected = torch.bincount(a.to(torch.int64), minlength=256).cpu().numpy().astype("int32")
        iters = 300 if H <= 1024 else 200

        out_cu, ms_cu = bench_op(cuda_lib.histogram_u8x4_warp, a, warmup=20, iters=iters)
        acc_cu = compute_accuracy_info(out_cu.cpu().numpy(), expected)

        best_gx, best_ms = None, float("inf")
        for gx, k in compiled:
            def run_tl(x, _k=k):
                out_tl.zero_()
                _k(x, out_tl)
                return out_tl

            _, ms = bench_op(run_tl, a, warmup=15, iters=120)
            if ms < best_ms:
                best_ms, best_gx = ms, gx

        k_best = dict(compiled)[best_gx]

        def run_best(x):
            out_tl.zero_()
            k_best(x, out_tl)
            return out_tl

        _, ms_tl = bench_op(run_best, a, warmup=20, iters=iters)
        acc_tl = compute_accuracy_info(out_tl.cpu().numpy(), expected)
        print(
            f"   u8 | CUDA (warp u8x4): {ms_cu:.4f}ms ({acc_cu}) | "
            f"TL-Opt (gx={best_gx}, u8x16 warp-smem): {ms_tl:.4f}ms ({acc_tl}) | CUDA/TL={ms_cu/ms_tl:.2f}x"
        )


if __name__ == "__main__":
    main()
