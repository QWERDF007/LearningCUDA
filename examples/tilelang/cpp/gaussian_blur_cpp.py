import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpp_loader import get_cpp_hosts  # noqa: E402

from bench_utils import bench_op, compute_accuracy_info, export_tl_so, load_cuda_baseline
from gaussian_blur import gaussian_h_dyn_tl, gaussian_v_reg4_dyn_tl, get_gaussian_weights

import cv2
import torch

torch.set_grad_enabled(False)


def main():
    cpp = get_cpp_hosts()
    cuda_lib = load_cuda_baseline("gaussian-blur", "gaussian_blur.cu", "gaussian_cuda_cpp_base")

    cases = [
        (1024, 1024, 5, 3, True),
        (2048, 2048, 9, 3, True),
        (2048, 2048, 15, 1, False),
    ]

    for H, W, ksz, CH, use_ufixed in cases:
        cal_dtype = "int32" if use_ufixed else "float64"
        w_dtype = "int16" if use_ufixed else "float64"
        print("-" * 95)
        print(f"gaussian-blur TileLang-C++ Example: H={H}, W={W}, ksz={ksz}, CH={CH}, cal={cal_dtype}")

        kh = gaussian_h_dyn_tl(CH, ksz, cal_dtype, w_dtype, bx=32, by=8)
        kv = gaussian_v_reg4_dyn_tl(CH, ksz, cal_dtype, w_dtype, bx=32, by=8)
        so_h = export_tl_so(kh, f"cpp_gauss_h_c{CH}_k{ksz}_{cal_dtype}")
        so_v = export_tl_so(kv, f"cpp_gauss_v_c{CH}_k{ksz}_{cal_dtype}")

        src = torch.randint(0, 256, (H, W, CH), dtype=torch.uint8, device="cuda")
        wx, wy, sigma = get_gaussian_weights(ksz, use_ufixed)
        expected = cv2.GaussianBlur(src.cpu().numpy(), (ksz, ksz), sigmaX=sigma, sigmaY=sigma)
        if CH == 1 and expected.ndim == 2:
            expected = expected[:, :, None]

        tmp = torch.empty((H, W, CH), dtype=torch.int32 if use_ufixed else torch.float64, device="cuda")
        dst_cu = torch.empty_like(src)
        dst_py = torch.empty_like(src)
        dst_b = torch.empty_like(src)
        iters = 300 if H <= 1024 else 150

        _, ms_cu = bench_op(cuda_lib.gaussian_blur_uint8_t, src, tmp, dst_cu, wx, wy, ksz, ksz, warmup=20, iters=iters)
        _, ms_py = bench_op(lambda x: (kh(x, tmp, wx), kv(tmp, dst_py, wy)), src, warmup=20, iters=iters)
        _, ms_b = bench_op(cpp.cpp_gaussian_blur, so_h, so_v, src, tmp, dst_b, wx, wy, warmup=20, iters=iters)

        acc_cu = compute_accuracy_info(dst_cu.cpu().numpy(), expected)
        acc_b = compute_accuracy_info(dst_b.cpu().numpy(), expected)
        print(
            f"   u8 | CUDA: {ms_cu:.4f}ms ({acc_cu}) | TL-Py: {ms_py:.4f}ms | "
            f"TL-C++-B (tvm_ffi): {ms_b:.4f}ms ({acc_b})"
        )


if __name__ == "__main__":
    main()
