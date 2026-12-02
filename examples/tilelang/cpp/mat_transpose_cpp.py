import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpp_loader import get_cpp_hosts  # noqa: E402

from bench_utils import bench_op, compute_accuracy_info, export_tl_cubin, export_tl_so, load_cuda_baseline
from mat_transpose import transpose_tl_v2_kernel

import torch

torch.set_grad_enabled(False)


def main():
    cpp = get_cpp_hosts()
    cuda_lib = load_cuda_baseline("mat-transpose", "mat_transpose.cu", "mat_transpose_cuda_cpp_base")

    cases = [
        (4096, 46000, "float32", torch.float32, 32, 64, 128, 8, 200),
        (4096, 46000, "uint8", torch.uint8, 32, 64, 128, 8, 200),
        (4091, 4093, "float32", torch.float32, 32, 32, 256, 0, 500),
        (4091, 4093, "uint8", torch.uint8, 32, 64, 128, 0, 500),
    ]

    for H, W, tl_dtype, torch_dtype, bm, bn, th, panel, iters in cases:
        print("-" * 95)
        print(f"mat-transpose TileLang-C++ Example: H={H}, W={W}, dtype={tl_dtype}")
        k = transpose_tl_v2_kernel(H, W, dtype=tl_dtype, block_M=bm, block_N=bn, threads=th, panel=panel)
        so_path = export_tl_so(k, f"cpp_trans_{tl_dtype}_{H}x{W}")
        cubin_path = export_tl_cubin(k, f"cpp_trans_{tl_dtype}_{H}x{W}")
        gx = (W + bn - 1) // bn
        gy = (H + bm - 1) // bm
        smem_bytes = bm * bn * (4 if tl_dtype == "float32" else 1) * 2

        if torch_dtype == torch.float32:
            a = torch.randn((H, W), dtype=torch_dtype, device="cuda")
            cu_fn = cuda_lib.mat_transpose_float
        else:
            a = torch.randint(0, 256, (H, W), dtype=torch_dtype, device="cuda")
            cu_fn = cuda_lib.mat_transpose_uint8_t

        expected = a.T.cpu().numpy()
        out_cu = torch.empty((W, H), dtype=torch_dtype, device="cuda")
        out_py = torch.empty_like(out_cu)
        out_b = torch.empty_like(out_cu)
        out_a = torch.empty_like(out_cu)

        _, ms_cu = bench_op(cu_fn, a, out_cu, warmup=20, iters=iters)
        _, ms_py = bench_op(k, a, out_py, warmup=20, iters=iters)
        _, ms_b = bench_op(cpp.cpp_mat_transpose, so_path, a, out_b, warmup=20, iters=iters)
        _, ms_a = bench_op(cpp.cubin_mat_transpose, cubin_path, a, out_a, gx, gy, th, smem_bytes, warmup=20, iters=iters)

        acc_b = compute_accuracy_info(out_b.cpu().numpy(), expected)
        acc_a = compute_accuracy_info(out_a.cpu().numpy(), expected)
        print(
            f"  CUDA: {ms_cu:.4f}ms | TL-Py: {ms_py:.4f}ms | "
            f"TL-C++-B (tvm_ffi): {ms_b:.4f}ms ({acc_b}) | "
            f"TL-C++-A (cubin): {ms_a:.4f}ms ({acc_a})"
        )


if __name__ == "__main__":
    main()
