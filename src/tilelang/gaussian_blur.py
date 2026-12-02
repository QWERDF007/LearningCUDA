import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_utils  # noqa: F401, E402

import cv2
import numpy as np
import torch
import tilelang
import tilelang.language as T


def _reflect101(coord, size):
    res = T.if_then_else(coord < 0, -coord, coord)
    res = T.if_then_else(res >= size, 2 * size - res - 2, res)
    return res


@tilelang.jit
def gaussian_h_dyn_tl(CH: int, ksz: int, cal_dtype: str = "int32", w_dtype: str = "int16", bx: int = 32, by: int = 8):
    """Dynamic-(H, W) horizontal Gaussian blur with register weights & unrolled interior fast-path."""
    H = T.dynamic("H")
    W = T.dynamic("W")
    rad = ksz // 2
    threads = bx * by

    @T.prim_func
    def main(
        Src: T.Tensor((H, W, CH), "uint8"),
        Tmp: T.Tensor((H, W, CH), cal_dtype),
        Wx: T.Tensor((ksz,), w_dtype),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=threads) as (gx, gy):
            sums = T.alloc_local((CH,), cal_dtype)
            w_reg = T.alloc_local((ksz,), cal_dtype)
            for k in T.unroll(ksz):
                w_reg[k] = T.Cast(cal_dtype, Wx[k])

            for tid in T.Parallel(threads):
                tx = tid % bx
                ty = tid // bx
                x = gx * bx + tx
                y = gy * by + ty
                if x < W and y < H:
                    for ch in T.unroll(CH):
                        sums[ch] = T.Cast(cal_dtype, 0)
                    if (x >= rad) and (x < W - rad):
                        for kx in T.unroll(-rad, rad + 1):
                            w = w_reg[kx + rad]
                            for ch in T.unroll(CH):
                                sums[ch] += T.Cast(cal_dtype, Src[y, x + kx, ch]) * w
                    else:
                        for kx in T.unroll(-rad, rad + 1):
                            xx = _reflect101(x + kx, W)
                            w = w_reg[kx + rad]
                            for ch in T.unroll(CH):
                                sums[ch] += T.Cast(cal_dtype, Src[y, xx, ch]) * w
                    for ch in T.unroll(CH):
                        Tmp[y, x, ch] = sums[ch]

    return main


@tilelang.jit
def gaussian_v_reg4_dyn_tl(CH: int, ksz: int, cal_dtype: str = "int32", w_dtype: str = "int16", bx: int = 32, by: int = 8):
    """Dynamic-(H, W) vertical Gaussian blur with 4-row vertical register tiling (reduces Tmp loads ~3x, zero SMEM)."""
    H = T.dynamic("H")
    W = T.dynamic("W")
    rad = ksz // 2
    V_STEP = 4
    threads = bx * by

    @T.prim_func
    def main(
        Tmp: T.Tensor((H, W, CH), cal_dtype),
        Dst: T.Tensor((H, W, CH), "uint8"),
        Wy: T.Tensor((ksz,), w_dtype),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by * V_STEP), threads=threads) as (gx, gy):
            vals = T.alloc_local((V_STEP, CH), cal_dtype)
            px = T.alloc_local((CH,), cal_dtype)
            w_reg = T.alloc_local((ksz,), cal_dtype)
            for k in T.unroll(ksz):
                w_reg[k] = T.Cast(cal_dtype, Wy[k])

            for tid in T.Parallel(threads):
                tx = tid % bx
                ty = tid // bx
                x = gx * bx + tx
                y0 = (gy * by + ty) * V_STEP
                if x < W and y0 < H:
                    for r in T.unroll(V_STEP):
                        for ch in T.unroll(CH):
                            vals[r, ch] = T.Cast(cal_dtype, 0)
                    if (y0 >= rad) and (y0 + V_STEP - 1 + rad < H):
                        for ky in range(-rad, rad + V_STEP):
                            for ch in T.unroll(CH):
                                px[ch] = Tmp[y0 + ky, x, ch]
                            for r in range(V_STEP):
                                if -rad + r <= ky <= rad + r:
                                    w = w_reg[ky - r + rad]
                                    for ch in T.unroll(CH):
                                        vals[r, ch] += px[ch] * w
                    else:
                        for ky in range(-rad, rad + V_STEP):
                            yy = _reflect101(y0 + ky, H)
                            for ch in T.unroll(CH):
                                px[ch] = Tmp[yy, x, ch]
                            for r in range(V_STEP):
                                if -rad + r <= ky <= rad + r:
                                    w = w_reg[ky - r + rad]
                                    for ch in T.unroll(CH):
                                        vals[r, ch] += px[ch] * w
                    for r in T.unroll(V_STEP):
                        if y0 + r < H:
                            for ch in T.unroll(CH):
                                if cal_dtype == "int32":
                                    v = (vals[r, ch] + (1 << 15)) >> 16
                                    Dst[y0 + r, x, ch] = T.Cast("uint8", T.max(0, T.min(255, v)))
                                else:
                                    iv = T.Cast("int32", T.nearbyint(vals[r, ch]))
                                    Dst[y0 + r, x, ch] = T.Cast("uint8", T.max(0, T.min(255, iv)))

    return main


def get_gaussian_weights(ksize: int, ufixed: bool):
    sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    k = cv2.getGaussianKernel(ksize, sigma, ktype=cv2.CV_64F).reshape(-1)
    if ufixed:
        ki = np.rint(k * 256.0).astype(np.int16)
        ki[ksize // 2] += 256 - int(ki.sum())
        t = torch.from_numpy(ki).cuda().contiguous()
    else:
        t = torch.from_numpy(k.astype(np.float64)).cuda().contiguous()
    return t, t, sigma
