import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "tilelang"))
from bench_utils import bench_op, compute_accuracy_info, inspect_codegen, load_cuda_baseline
from blur import blur_h_dyn_tl, blur_v_reg4_dyn_tl

import cv2
import torch

torch.set_grad_enabled(False)


def main():
    cuda_lib = load_cuda_baseline("blur", "blur.cu", "blur_cuda_py_base")

    cases = [
        (4096, 4096, 3, 9, torch.uint8, "uint8", "int32"),
        (4096, 4096, 1, 15, torch.uint8, "uint8", "int32"),
        (4096, 4096, 1, 15, torch.float32, "float32", "float32"),
    ]
    h_tiles = [(32, 8), (64, 4)]
    v_tiles = [(32, 8), (64, 4)]

    t0 = time.perf_counter()
    kh_dyn = blur_h_dyn_tl(3, 9, "uint8", "int32", bx=32, by=8)
    kv_dyn = blur_v_reg4_dyn_tl(3, 9, "uint8", "int32", bx=32, by=8)
    print(f"[Dynamic JIT] blur k=9 ch=3 u8 reg-tiled kernels compiled once in {time.perf_counter() - t0:.3f}s")
    inspect_codegen(kh_dyn, "blur_h_dyn_32x8")
    inspect_codegen(kv_dyn, "blur_v_reg4_32x8")

    src_1k = torch.randint(0, 256, (1024, 1024, 3), dtype=torch.uint8, device="cuda")
    tmp_1k = torch.empty((1024, 1024, 3), dtype=torch.int32, device="cuda")
    dst_1k = torch.empty_like(src_1k)
    kh_dyn(src_1k, tmp_1k)
    kv_dyn(tmp_1k, dst_1k)
    ref_1k = cv2.blur(src_1k.cpu().numpy(), (9, 9))
    print(f"  [Dynamic 1024x1024 ch=3 K=9 u8] {compute_accuracy_info(dst_1k.cpu().numpy(), ref_1k)}")

    for H, W, CH, ksz, torch_dtype, tl_dtype, cal_dtype in cases:
        print("-" * 95)
        print(f"blur TileLang-Python Example: H={H}, W={W}, CH={CH}, ksize={ksz}, dtype={tl_dtype}")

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

        _, ms_cu = bench_op(cu_fn, src_cu, ksz, out_cu, tmp_cu, warmup=20, iters=200)
        acc_cu = compute_accuracy_info(out_cu.view(H, W, CH).cpu().numpy(), expected)

        tmp_torch = tmp_cu.view(H, W, CH)
        out_tl = torch.empty_like(src)

        best_cfg, best_ms = None, float("inf")
        compiled_h = [(bh, blur_h_dyn_tl(CH, ksz, tl_dtype, cal_dtype, bx=bh[0], by=bh[1])) for bh in h_tiles]
        compiled_v = [(bv, blur_v_reg4_dyn_tl(CH, ksz, tl_dtype, cal_dtype, bx=bv[0], by=bv[1])) for bv in v_tiles]
        for h_cfg, kh in compiled_h:
            for v_cfg, kv in compiled_v:
                def run_tl(x, _kh=kh, _kv=kv):
                    _kh(x, tmp_torch)
                    _kv(tmp_torch, out_tl)
                    return out_tl

                _, ms = bench_op(run_tl, src, warmup=10, iters=80)
                if ms < best_ms:
                    best_ms, best_cfg = ms, (h_cfg, v_cfg)

        kh_best = dict(compiled_h)[best_cfg[0]]
        kv_best = dict(compiled_v)[best_cfg[1]]

        def run_best(x):
            kh_best(x, tmp_torch)
            kv_best(tmp_torch, out_tl)
            return out_tl

        _, ms_tl = bench_op(run_best, src, warmup=20, iters=200)
        acc_tl = compute_accuracy_info(out_tl.cpu().numpy(), expected)
        print(
            f"  CUDA: {ms_cu:.4f}ms ({acc_cu}) | "
            f"TL-Opt H={best_cfg[0]} V={best_cfg[1]}: {ms_tl:.4f}ms ({acc_tl}) | Ratio CUDA/TL={ms_cu/ms_tl:.2f}x"
        )


if __name__ == "__main__":
    main()
