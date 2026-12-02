import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "tilelang"))
from bench_utils import bench_op, compute_accuracy_info, inspect_codegen, load_cuda_baseline
from reduce import reduce_tl_v2_2stage_dyn, reduce_tl_v2_stage2_to_f32, reduce_tl_v2_warp_atomic_dyn

import torch

torch.set_grad_enabled(False)


def main():
    cuda_lib = load_cuda_baseline("reduce", "reduce.cu", "reduce_cuda_py_base")

    candidates = [
        (164, 1024, 256),
        (246, 1024, 256),
        (328, 1024, 256),
        (512, 1024, 256),
        (328, 2048, 256),
    ]

    t0 = time.perf_counter()
    compiled_2s = []
    for gx, tm, th in candidates:
        pad_m = max(th, 1 << (gx - 1).bit_length())
        k1 = reduce_tl_v2_2stage_dyn(grid_x=gx, tile_M=tm, threads=th)
        k2 = reduce_tl_v2_stage2_to_f32(M=gx, pad_M=pad_m)
        partials = torch.empty((gx,), dtype=torch.float64, device="cuda")
        compiled_2s.append(((gx, tm, th), k1, k2, partials))

    k_atomic = reduce_tl_v2_warp_atomic_dyn(grid_x=328, tile_M=1024, threads=256)
    print(f"[Dynamic JIT] {len(candidates)} dynamic-N 2stage + 1 atomic kernel compiled in {time.perf_counter() - t0:.3f}s")
    inspect_codegen(compiled_2s[2][1], "reduce_2stage_328x1024")
    inspect_codegen(k_atomic, "reduce_atomic_328x1024")

    out_tl = torch.empty((1, 1), dtype=torch.float32, device="cuda")
    out64 = torch.zeros((1,), dtype=torch.float64, device="cuda")

    for H, W in [(1024, 4096), (4096, 4096), (40961, 4096)]:
        N = H * W
        print("-" * 95)
        print(f"reduce TileLang-Python Example: H={H}, W={W} (N={N})")
        a = torch.randn((H, W), dtype=torch.float32, device="cuda")
        a_flat = a.view(-1)
        expected = float(a.cpu().numpy().sum())
        iters = 200 if H > 10000 else 500

        out_cuda, ms_cuda = bench_op(cuda_lib.reduce_sum, a, warmup=20, iters=iters)
        acc_cuda = compute_accuracy_info(out_cuda.cpu().numpy()[0, 0], expected)

        best_cfg, best_ms = None, float("inf")
        for cfg, k1, k2, partials in compiled_2s:
            def run_2s(x, _k1=k1, _k2=k2, _p=partials):
                _k1(x, _p)
                _k2(_p, out_tl)
                return out_tl

            _, ms = bench_op(run_2s, a_flat, warmup=15, iters=iters)
            if ms < best_ms:
                best_ms, best_cfg = ms, cfg
        acc_tl = compute_accuracy_info(out_tl.cpu().numpy()[0, 0], expected)

        def run_atomic(x):
            out64.zero_()
            k_atomic(x, out64)
            return out64

        _, ms_atom = bench_op(run_atomic, a_flat, warmup=15, iters=iters)
        acc_atom = compute_accuracy_info(float(out64.cpu().numpy()[0]), expected)

        print(
            f"  CUDA: {ms_cuda:.4f}ms ({acc_cuda}) | "
            f"TL-Opt 2stage {best_cfg}: {best_ms:.4f}ms ({acc_tl}) [CUDA/TL={ms_cuda/best_ms:.2f}x] | "
            f"TL-Atomic: {ms_atom:.4f}ms ({acc_atom}) [CUDA/Atom={ms_cuda/ms_atom:.2f}x]"
        )


if __name__ == "__main__":
    main()
