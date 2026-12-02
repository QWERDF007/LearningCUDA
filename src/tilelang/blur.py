import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_utils  # noqa: F401, E402

import tilelang
import tilelang.language as T


def _reflect101(coord, size):
    res = T.if_then_else(coord < 0, -coord, coord)
    res = T.if_then_else(res >= size, 2 * size - res - 2, res)
    return res


@tilelang.jit
def blur_h_dyn_tl(CH: int, ksz: int, in_dtype: str, cal_dtype: str, bx: int = 32, by: int = 8):
    """Dynamic-(H, W) horizontal box blur with L1-cached coalesced warp reads + unrolled interior."""
    H = T.dynamic("H")
    W = T.dynamic("W")
    rad = ksz // 2
    threads = bx * by

    @T.prim_func
    def main(
        Src: T.Tensor((H, W, CH), in_dtype),
        Tmp: T.Tensor((H, W, CH), cal_dtype),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=threads) as (gx, gy):
            sums = T.alloc_local((CH,), cal_dtype)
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
                            for ch in T.unroll(CH):
                                sums[ch] += T.Cast(cal_dtype, Src[y, x + kx, ch])
                    else:
                        for kx in T.unroll(-rad, rad + 1):
                            xx = _reflect101(x + kx, W)
                            for ch in T.unroll(CH):
                                sums[ch] += T.Cast(cal_dtype, Src[y, xx, ch])
                    for ch in T.unroll(CH):
                        Tmp[y, x, ch] = sums[ch]

    return main


@tilelang.jit
def blur_v_reg4_dyn_tl(CH: int, ksz: int, out_dtype: str, cal_dtype: str, bx: int = 32, by: int = 8):
    """Dynamic-(H, W) vertical box blur with 4-row vertical register tiling (reduces Tmp loads ~3x, zero SMEM)."""
    H = T.dynamic("H")
    W = T.dynamic("W")
    rad = ksz // 2
    V_STEP = 4
    threads = bx * by
    inv_area = 1.0 / float(ksz * ksz)

    @T.prim_func
    def main(
        Tmp: T.Tensor((H, W, CH), cal_dtype),
        Dst: T.Tensor((H, W, CH), out_dtype),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by * V_STEP), threads=threads) as (gx, gy):
            vals = T.alloc_local((V_STEP, CH), cal_dtype)
            px = T.alloc_local((CH,), cal_dtype)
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
                                    for ch in T.unroll(CH):
                                        vals[r, ch] += px[ch]
                    else:
                        for ky in range(-rad, rad + V_STEP):
                            yy = _reflect101(y0 + ky, H)
                            for ch in T.unroll(CH):
                                px[ch] = Tmp[yy, x, ch]
                            for r in range(V_STEP):
                                if -rad + r <= ky <= rad + r:
                                    for ch in T.unroll(CH):
                                        vals[r, ch] += px[ch]
                    for r in T.unroll(V_STEP):
                        if y0 + r < H:
                            for ch in T.unroll(CH):
                                val_f = T.Cast("float32", vals[r, ch]) * T.float32(inv_area)
                                if out_dtype == "uint8":
                                    iv = T.Cast("int32", T.round(val_f))
                                    Dst[y0 + r, x, ch] = T.Cast("uint8", T.max(0, T.min(255, iv)))
                                else:
                                    Dst[y0 + r, x, ch] = val_f

    return main
