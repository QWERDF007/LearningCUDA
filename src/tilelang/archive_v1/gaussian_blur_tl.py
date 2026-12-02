import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import bench_op, compute_accuracy_info, count_code_lines, load_cuda_baseline

import cv2
import numpy as np
import torch
import tilelang
import tilelang.language as T

torch.set_grad_enabled(False)


def _reflect101(coord, size):
    res = T.if_then_else(coord < 0, -coord, coord)
    res = T.if_then_else(res >= size, 2 * size - res - 2, res)
    return res


@tilelang.jit
def gaussian_h_ufixed_tl(H: int, W: int, CH: int, ksz: int, bx: int = 32, by: int = 8):
    rad = ksz // 2

    @T.prim_func
    def main(
        Src: T.Tensor((H, W, CH), "uint8"),
        Tmp: T.Tensor((H, W, CH), "int32"),
        Wx: T.Tensor((ksz,), "int16"),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=bx * by) as (gx, gy):
            sums = T.alloc_local((CH,), "int32")
            for tid in T.Parallel(bx * by):
                x = gx * bx + (tid % bx)
                y = gy * by + (tid // bx)
                if x < W and y < H:
                    for ch in T.serial(CH):
                        sums[ch] = T.int32(0)
                    if (x >= rad) and (x < W - rad):
                        for kx in T.serial(-rad, rad + 1):
                            w = T.Cast("int32", Wx[kx + rad])
                            for ch in T.serial(CH):
                                sums[ch] += T.Cast("int32", Src[y, x + kx, ch]) * w
                    else:
                        for kx in T.serial(-rad, rad + 1):
                            xx = _reflect101(x + kx, W)
                            w = T.Cast("int32", Wx[kx + rad])
                            for ch in T.serial(CH):
                                sums[ch] += T.Cast("int32", Src[y, xx, ch]) * w
                    for ch in T.serial(CH):
                        Tmp[y, x, ch] = sums[ch]

    return main


@tilelang.jit
def gaussian_v_ufixed_tl(H: int, W: int, CH: int, ksz: int, bx: int = 32, by: int = 8):
    rad = ksz // 2

    @T.prim_func
    def main(
        Tmp: T.Tensor((H, W, CH), "int32"),
        Dst: T.Tensor((H, W, CH), "uint8"),
        Wy: T.Tensor((ksz,), "int16"),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=bx * by) as (gx, gy):
            sums = T.alloc_local((CH,), "int32")
            for tid in T.Parallel(bx * by):
                x = gx * bx + (tid % bx)
                y = gy * by + (tid // bx)
                if x < W and y < H:
                    for ch in T.serial(CH):
                        sums[ch] = T.int32(0)
                    if (y >= rad) and (y < H - rad):
                        for ky in T.serial(-rad, rad + 1):
                            w = T.Cast("int32", Wy[ky + rad])
                            for ch in T.serial(CH):
                                sums[ch] += Tmp[y + ky, x, ch] * w
                    else:
                        for ky in T.serial(-rad, rad + 1):
                            yy = _reflect101(y + ky, H)
                            w = T.Cast("int32", Wy[ky + rad])
                            for ch in T.serial(CH):
                                sums[ch] += Tmp[yy, x, ch] * w
                    for ch in T.serial(CH):
                        v = (sums[ch] + (1 << 15)) >> 16
                        Dst[y, x, ch] = T.Cast("uint8", T.max(0, T.min(255, v)))

    return main


def _ufixed_weights(ksize: int):
    sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    k = cv2.getGaussianKernel(ksize, sigma, ktype=cv2.CV_64F).reshape(-1)
    ki = np.rint(k * 256.0).astype(np.int16)
    ki[ksize // 2] += 256 - int(ki.sum())
    t = torch.from_numpy(ki).cuda().contiguous()
    return t, t


def main():
    cuda_lib = load_cuda_baseline("gaussian-blur", "gaussian_blur.cu", "gaussian_cuda_base")
    cuda_loc = count_code_lines(Path(__file__).resolve().parents[2] / "cuda" / "gaussian-blur" / "gaussian_blur.cu")
    print(f"[INFO] Native CUDA LoC: {cuda_loc} | TileLang Pilot LoC: {count_code_lines(Path(__file__))}")

    for H, W, ksz, CH in [(1024, 1024, 5, 3), (2048, 2048, 9, 3)]:
        print("-" * 85)
        print(f"gaussian-blur (u8 ufixedpoint16) Pilot: H={H}, W={W}, ksz={ksz}, CH={CH}")

        t0 = time.perf_counter()
        kh = gaussian_h_ufixed_tl(H, W, CH, ksz)
        kv = gaussian_v_ufixed_tl(H, W, CH, ksz)
        jit_s = time.perf_counter() - t0
        print(f"[JIT] TileLang compile H+V: {jit_s:.3f}s")

        src = torch.randint(0, 256, (H, W, CH), dtype=torch.uint8, device="cuda")
        tmp_cu = torch.empty((H, W, CH), dtype=torch.int32, device="cuda")
        dst_cu = torch.empty_like(src)
        tmp_tl = torch.empty((H, W, CH), dtype=torch.int32, device="cuda")
        dst_tl = torch.empty_like(src)
        wx, wy = _ufixed_weights(ksz)

        sigma = 0.3 * ((ksz - 1) * 0.5 - 1) + 0.8
        expected = cv2.GaussianBlur(src.cpu().numpy(), (ksz, ksz), sigmaX=sigma, sigmaY=sigma)
        iters = 300 if H <= 1024 else 150

        _, ms_cu = bench_op(cuda_lib.gaussian_blur_uint8_t, src, tmp_cu, dst_cu, wx, wy, ksz, ksz, warmup=20, iters=iters)
        acc_cu = compute_accuracy_info(dst_cu.cpu().numpy(), expected)

        def run_tl(x):
            kh(x, tmp_tl, wx)
            kv(tmp_tl, dst_tl, wy)
            return dst_tl

        _, ms_tl = bench_op(run_tl, src, warmup=20, iters=iters)
        acc_tl = compute_accuracy_info(dst_tl.cpu().numpy(), expected)
        print(f"   u8 | CUDA: {ms_cu:.4f}ms ({acc_cu}) | TL-Py: {ms_tl:.4f}ms ({acc_tl}) | CUDA/TL={ms_cu/ms_tl:.2f}x")


if __name__ == "__main__":
    main()
