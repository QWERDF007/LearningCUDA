import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpp_loader import get_cpp_hosts  # noqa: E402

from bench_utils import bench_op, compute_accuracy_info, export_tl_so, load_cuda_baseline
from reduce import reduce_tl_v2_2stage_dyn, reduce_tl_v2_stage2_to_f32, reduce_tl_v2_warp_atomic_dyn

import torch

torch.set_grad_enabled(False)


def main():
    cpp = get_cpp_hosts()
    cuda_lib = load_cuda_baseline("reduce", "reduce.cu", "reduce_cuda_cpp_base")

    gx, tm, th = 328, 2048, 256
    pad_m = 512
    k1 = reduce_tl_v2_2stage_dyn(grid_x=gx, tile_M=tm, threads=th)
    k2 = reduce_tl_v2_stage2_to_f32(M=gx, pad_M=pad_m)
    k_atom = reduce_tl_v2_warp_atomic_dyn(grid_x=328, tile_M=1024, threads=256)

    so1 = export_tl_so(k1, "cpp_reduce_s1")
    so2 = export_tl_so(k2, "cpp_reduce_s2")
    so_atom = export_tl_so(k_atom, "cpp_reduce_atom")

    partials = torch.empty((gx,), dtype=torch.float64, device="cuda")
    out_py = torch.empty((1, 1), dtype=torch.float32, device="cuda")
    out_cpp = torch.empty((1, 1), dtype=torch.float32, device="cuda")
    out64_cpp = torch.zeros((1,), dtype=torch.float64, device="cuda")

    for H, W in [(1024, 4096), (4096, 4096), (40961, 4096)]:
        N = H * W
        print("-" * 95)
        print(f"reduce TileLang-C++ Example: H={H}, W={W} (N={N})")
        a = torch.randn((H, W), dtype=torch.float32, device="cuda")
        a_flat = a.view(-1)
        expected = float(a.cpu().numpy().sum())
        iters = 200 if H > 10000 else 500

        out_cu, ms_cu = bench_op(cuda_lib.reduce_sum, a, warmup=20, iters=iters)
        _, ms_py = bench_op(lambda x: (k1(x, partials), k2(partials, out_py)), a_flat, warmup=20, iters=iters)
        _, ms_b = bench_op(cpp.cpp_reduce_2stage, so1, so2, a_flat, partials, out_cpp, warmup=20, iters=iters)
        _, ms_atom = bench_op(cpp.cpp_reduce_atomic, so_atom, a_flat, out64_cpp, warmup=20, iters=iters)

        acc_cu = compute_accuracy_info(out_cu.cpu().numpy()[0, 0], expected)
        acc_b = compute_accuracy_info(out_cpp.cpu().numpy()[0, 0], expected)
        acc_atom = compute_accuracy_info(float(out64_cpp.cpu().numpy()[0]), expected)
        print(
            f"  CUDA: {ms_cu:.4f}ms ({acc_cu}) | TL-Py: {ms_py:.4f}ms | "
            f"TL-C++-B (2stage): {ms_b:.4f}ms ({acc_b}) | "
            f"TL-C++-B (atomic): {ms_atom:.4f}ms ({acc_atom})"
        )


if __name__ == "__main__":
    main()
