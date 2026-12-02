import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "tilelang"))
from bench_utils import bench_op, compute_accuracy_info, inspect_codegen, load_cuda_baseline
from mat_transpose import autotune_transpose, transpose_tl_dynamic_kernel

import torch

torch.set_grad_enabled(False)


def main():
    cuda_lib = load_cuda_baseline("mat-transpose", "mat_transpose.cu", "mat_transpose_cuda_py_base")

    t0 = time.perf_counter()
    dyn_f32 = transpose_tl_dynamic_kernel("float32", 32, 64, 256)
    dyn_u8 = transpose_tl_dynamic_kernel("uint8", 64, 64, 256)
    print(f"[Dynamic JIT] f32 + u8 compiled once in {time.perf_counter() - t0:.3f}s")
    inspect_codegen(dyn_u8, "dyn_u8_64x64")

    for H, W in [(4096, 46000), (4091, 4093)]:
        print("-" * 95)
        print(f"mat-transpose TileLang-Python Example: H={H}, W={W}")
        iters = 200 if H * W > 100_000_000 else 500

        a_f32 = torch.randn((H, W), dtype=torch.float32, device="cuda")
        out_cu_f32 = torch.empty((W, H), dtype=torch.float32, device="cuda")
        expected_f32 = a_f32.T.cpu().numpy()

        _, ms_cu_f32 = bench_op(cuda_lib.mat_transpose_float, a_f32, out_cu_f32, warmup=20, iters=iters)
        acc_cu_f32 = compute_accuracy_info(out_cu_f32.cpu().numpy(), expected_f32)

        best_k_f32, best_cfg_f32, _ = autotune_transpose(a_f32, out_cu_f32, "float32")
        out_tl_f32 = torch.empty((W, H), dtype=torch.float32, device="cuda")
        _, ms_tl_f32 = bench_op(best_k_f32, a_f32, out_tl_f32, warmup=20, iters=iters)
        acc_tl_f32 = compute_accuracy_info(out_tl_f32.cpu().numpy(), expected_f32)
        inspect_codegen(best_k_f32, f"best_f32_{H}x{W}")

        out_dyn_f32 = torch.empty((W, H), dtype=torch.float32, device="cuda")
        _, ms_dyn_f32 = bench_op(dyn_f32, a_f32, out_dyn_f32, warmup=20, iters=iters)
        acc_dyn_f32 = compute_accuracy_info(out_dyn_f32.cpu().numpy(), expected_f32)

        print(
            f"  f32 | CUDA: {ms_cu_f32:.4f}ms ({acc_cu_f32}) | "
            f"TL-Opt {best_cfg_f32}: {ms_tl_f32:.4f}ms ({acc_tl_f32}) [CUDA/TL={ms_cu_f32/ms_tl_f32:.2f}x] | "
            f"TL-Dyn: {ms_dyn_f32:.4f}ms ({acc_dyn_f32})"
        )

        a_u8 = torch.randint(0, 256, (H, W), dtype=torch.uint8, device="cuda")
        out_cu_u8 = torch.empty((W, H), dtype=torch.uint8, device="cuda")
        expected_u8 = a_u8.T.cpu().numpy()

        _, ms_cu_u8 = bench_op(cuda_lib.mat_transpose_uint8_t, a_u8, out_cu_u8, warmup=20, iters=iters)
        acc_cu_u8 = compute_accuracy_info(out_cu_u8.cpu().numpy(), expected_u8)

        best_k_u8, best_cfg_u8, _ = autotune_transpose(a_u8, out_cu_u8, "uint8")
        out_tl_u8 = torch.empty((W, H), dtype=torch.uint8, device="cuda")
        _, ms_tl_u8 = bench_op(best_k_u8, a_u8, out_tl_u8, warmup=20, iters=iters)
        acc_tl_u8 = compute_accuracy_info(out_tl_u8.cpu().numpy(), expected_u8)
        inspect_codegen(best_k_u8, f"best_u8_{H}x{W}")

        out_dyn_u8 = torch.empty((W, H), dtype=torch.uint8, device="cuda")
        _, ms_dyn_u8 = bench_op(dyn_u8, a_u8, out_dyn_u8, warmup=20, iters=iters)
        acc_dyn_u8 = compute_accuracy_info(out_dyn_u8.cpu().numpy(), expected_u8)

        print(
            f"   u8 | CUDA: {ms_cu_u8:.4f}ms ({acc_cu_u8}) | "
            f"TL-Opt {best_cfg_u8}: {ms_tl_u8:.4f}ms ({acc_tl_u8}) [CUDA/TL={ms_cu_u8/ms_tl_u8:.2f}x] | "
            f"TL-Dyn: {ms_dyn_u8:.4f}ms ({acc_dyn_u8})"
        )


if __name__ == "__main__":
    main()
