import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpp_loader import get_cpp_hosts  # noqa: E402

from bench_utils import bench_op, compute_accuracy_info, export_tl_cubin, export_tl_so, load_cuda_baseline
from blur import blur_h_dyn_tl, blur_v_reg4_dyn_tl

import cv2
import torch

torch.set_grad_enabled(False)


def main():
    cpp = get_cpp_hosts()
    cuda_lib = load_cuda_baseline("blur", "blur.cu", "blur_cuda_cpp_base")

    cases = [
        (4096, 4096, 3, 9, torch.uint8, "uint8", "int32"),
        (4096, 4096, 1, 15, torch.uint8, "uint8", "int32"),
        (4096, 4096, 1, 15, torch.float32, "float32", "float32"),
    ]
    bx, by = 32, 8

    for H, W, CH, ksz, torch_dtype, tl_dtype, cal_dtype in cases:
        print("-" * 95)
        print(f"blur TileLang-C++ Example: H={H}, W={W}, CH={CH}, ksize={ksz}, dtype={tl_dtype}")

        kh = blur_h_dyn_tl(CH, ksz, tl_dtype, cal_dtype, bx=bx, by=by)
        kv = blur_v_reg4_dyn_tl(CH, ksz, tl_dtype, cal_dtype, bx=bx, by=by)
        tag = f"cpp_blur_{tl_dtype}_c{CH}_k{ksz}"
        so_h = export_tl_so(kh, f"{tag}_h")
        so_v = export_tl_so(kv, f"{tag}_v")
        cubin_h = export_tl_cubin(kh, f"{tag}_h")
        cubin_v = export_tl_cubin(kv, f"{tag}_v")

        shape_cu = (H, W, CH) if CH > 1 else (H, W)
        if torch_dtype == torch.uint8:
            src_cu = torch.randint(0, 256, shape_cu, dtype=torch.uint8, device="cuda")
            tmp_cu = torch.empty(shape_cu, dtype=torch.int32, device="cuda")
            cu_fn = cuda_lib.blur_uint8_t
        else:
            src_cu = torch.rand(shape_cu, dtype=torch.float32, device="cuda")
            tmp_cu = torch.empty(shape_cu, dtype=torch.float32, device="cuda")
            cu_fn = cuda_lib.blur_float

        src = src_cu.view(H, W, CH)
        out_cu = torch.empty_like(src_cu)
        expected = cv2.blur(src_cu.cpu().numpy(), (ksz, ksz))
        if CH == 1 and expected.ndim == 2:
            expected = expected[:, :, None]

        tmp = tmp_cu.view(H, W, CH)
        out_py = torch.empty_like(src)
        out_b = torch.empty_like(src)
        out_a = torch.empty_like(src)

        gx_h = (W + bx - 1) // bx
        gy_h = (H + by - 1) // by
        gx_v = gx_h
        gy_v = (H + by * 4 - 1) // (by * 4)

        _, ms_cu = bench_op(cu_fn, src_cu, ksz, out_cu, tmp_cu, warmup=20, iters=200)
        _, ms_py = bench_op(lambda x: (kh(x, tmp), kv(tmp, out_py)), src, warmup=20, iters=200)
        _, ms_b = bench_op(cpp.cpp_blur, so_h, so_v, src, tmp, out_b, warmup=20, iters=200)
        _, ms_a = bench_op(
            cpp.cubin_blur_hv, cubin_h, cubin_v, src, tmp, out_a, gx_h, gy_h, gx_v, gy_v, bx * by, warmup=20, iters=200
        )

        acc_b = compute_accuracy_info(out_b.cpu().numpy(), expected)
        acc_a = compute_accuracy_info(out_a.cpu().numpy(), expected)
        print(
            f"  CUDA: {ms_cu:.4f}ms | TL-Py: {ms_py:.4f}ms | "
            f"TL-C++-B (tvm_ffi): {ms_b:.4f}ms ({acc_b}) | "
            f"TL-C++-A (cubin): {ms_a:.4f}ms ({acc_a})"
        )


if __name__ == "__main__":
    main()
