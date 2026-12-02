import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpp_loader import get_cpp_hosts  # noqa: E402

from bench_utils import bench_op, compute_accuracy_info, export_tl_cubin, export_tl_so, load_cuda_baseline
from histogram import histogram_u8_v2_warp_dyn_tl

import torch

torch.set_grad_enabled(False)


def main():
    cpp = get_cpp_hosts()
    cuda_lib = load_cuda_baseline("histogram", "histogram.cu", "histogram_cuda_cpp_base")

    gx = 656
    threads = 256
    smem_bytes = (threads // 32) * 256 * 4
    k_hist = histogram_u8_v2_warp_dyn_tl(grid_x=gx, threads=threads)
    so_hist = export_tl_so(k_hist, f"cpp_hist_gx{gx}")
    cubin_hist = export_tl_cubin(k_hist, f"cpp_hist_gx{gx}")

    out_py = torch.zeros((256,), dtype=torch.int32, device="cuda")
    out_b = torch.zeros((256,), dtype=torch.int32, device="cuda")
    out_a = torch.zeros((256,), dtype=torch.int32, device="cuda")

    for H, W in [(1024, 1024), (4096, 4096)]:
        N = H * W
        print("-" * 95)
        print(f"histogram TileLang-C++ Example: H={H}, W={W} (N={N})")

        a = torch.randint(0, 256, (N,), dtype=torch.uint8, device="cuda")
        expected = torch.bincount(a.to(torch.int64), minlength=256).cpu().numpy().astype("int32")
        iters = 300 if H <= 1024 else 200

        out_cu, ms_cu = bench_op(cuda_lib.histogram_u8x4_warp, a, warmup=20, iters=iters)
        _, ms_py = bench_op(lambda x: (out_py.zero_(), k_hist(x, out_py)), a, warmup=20, iters=iters)
        _, ms_b = bench_op(cpp.cpp_histogram, so_hist, a, out_b, warmup=20, iters=iters)
        _, ms_a = bench_op(cpp.cubin_histogram, cubin_hist, a, out_a, gx, threads, smem_bytes, warmup=20, iters=iters)

        acc_cu = compute_accuracy_info(out_cu.cpu().numpy(), expected)
        acc_b = compute_accuracy_info(out_b.cpu().numpy(), expected)
        acc_a = compute_accuracy_info(out_a.cpu().numpy(), expected)
        print(
            f"   u8 | CUDA: {ms_cu:.4f}ms ({acc_cu}) | TL-Py: {ms_py:.4f}ms | "
            f"TL-C++-B (tvm_ffi): {ms_b:.4f}ms ({acc_b}) | "
            f"TL-C++-A (cubin): {ms_a:.4f}ms ({acc_a})"
        )


if __name__ == "__main__":
    main()
