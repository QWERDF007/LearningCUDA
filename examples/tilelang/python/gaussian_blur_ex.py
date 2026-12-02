import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "tilelang"))
from bench_utils import bench_op, compute_accuracy_info, inspect_codegen, load_cuda_baseline
from gaussian_blur import gaussian_h_dyn_tl, gaussian_v_reg4_dyn_tl, get_gaussian_weights

import cv2
import torch

torch.set_grad_enabled(False)


def main():
    cuda_lib = load_cuda_baseline("gaussian-blur", "gaussian_blur.cu", "gaussian_cuda_py_base")

    h_tiles = [(64, 4), (32, 8)]
    v_tiles = [(32, 8), (64, 4)]

    cases = [
        (1024, 1024, 5, 3, True),
        (2048, 2048, 9, 3, True),
        (2048, 2048, 15, 1, False),
    ]

    for H, W, ksz, CH, use_ufixed in cases:
        cal_dtype = "int32" if use_ufixed else "float64"
        w_dtype = "int16" if use_ufixed else "float64"
        print("-" * 95)
        print(f"gaussian-blur TileLang-Python Example: H={H}, W={W}, ksz={ksz}, CH={CH}, cal={cal_dtype}")

        src = torch.randint(0, 256, (H, W, CH), dtype=torch.uint8, device="cuda")
        wx, wy, sigma = get_gaussian_weights(ksz, use_ufixed)
        expected = cv2.GaussianBlur(src.cpu().numpy(), (ksz, ksz), sigmaX=sigma, sigmaY=sigma)
        if CH == 1 and expected.ndim == 2:
            expected = expected[:, :, None]

        tmp_cu = torch.empty((H, W, CH), dtype=torch.int32 if use_ufixed else torch.float64, device="cuda")
        dst_cu = torch.empty_like(src)
        tmp_tl = torch.empty_like(tmp_cu)
        dst_tl = torch.empty_like(src)
        iters = 300 if H <= 1024 else 150

        _, ms_cu = bench_op(cuda_lib.gaussian_blur_uint8_t, src, tmp_cu, dst_cu, wx, wy, ksz, ksz, warmup=20, iters=iters)
        acc_cu = compute_accuracy_info(dst_cu.cpu().numpy(), expected)

        compiled_h = [(bh, gaussian_h_dyn_tl(CH, ksz, cal_dtype, w_dtype, bx=bh[0], by=bh[1])) for bh in h_tiles]
        compiled_v = [(bv, gaussian_v_reg4_dyn_tl(CH, ksz, cal_dtype, w_dtype, bx=bv[0], by=bv[1])) for bv in v_tiles]
        if ksz == 9:
            inspect_codegen(compiled_h[0][1], "gauss_h_dyn_k9")
            inspect_codegen(compiled_v[0][1], "gauss_v_reg4_k9")

        best_cfg, best_ms = None, float("inf")
        for h_cfg, kh in compiled_h:
            for v_cfg, kv in compiled_v:
                def run_tl(x, _kh=kh, _kv=kv):
                    _kh(x, tmp_tl, wx)
                    _kv(tmp_tl, dst_tl, wy)
                    return dst_tl

                _, ms = bench_op(run_tl, src, warmup=10, iters=80)
                if ms < best_ms:
                    best_ms, best_cfg = ms, (h_cfg, v_cfg)

        kh_best = dict(compiled_h)[best_cfg[0]]
        kv_best = dict(compiled_v)[best_cfg[1]]

        def run_best(x):
            kh_best(x, tmp_tl, wx)
            kv_best(tmp_tl, dst_tl, wy)
            return dst_tl

        _, ms_tl = bench_op(run_best, src, warmup=20, iters=iters)
        acc_tl = compute_accuracy_info(dst_tl.cpu().numpy(), expected)
        print(
            f"   u8 | CUDA: {ms_cu:.4f}ms ({acc_cu}) | "
            f"TL-Opt H={best_cfg[0]} V={best_cfg[1]}: {ms_tl:.4f}ms ({acc_tl}) | CUDA/TL={ms_cu/ms_tl:.2f}x"
        )


if __name__ == "__main__":
    main()
