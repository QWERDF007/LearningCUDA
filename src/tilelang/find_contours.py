import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_utils  # noqa: F401, E402

import numpy as np
import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def classify_boundary_v1_atomic_tl(H: int, W: int, bx: int = 32, by: int = 8):
    """Scalar-atomic reference Kernel 1 for direct v1 vs v2 speedup comparison."""
    @T.prim_func
    def main(
        Src: T.Tensor((H, W), "uint8"),
        NbMask: T.Tensor((H, W), "uint8"),
        CandKeys: T.Tensor((2 * H * W,), "int32"),
        CandCount: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=bx * by) as (gx, gy):
            smem = T.alloc_shared((by + 2, bx + 2), "uint8")
            for i in T.Parallel((by + 2) * (bx + 2)):
                sy = i // (bx + 2)
                sx = i % (bx + 2)
                iy = gy * by + sy - 1
                ix = gx * bx + sx - 1
                smem[sy, sx] = T.if_then_else(
                    (ix >= 0) and (ix < W) and (iy >= 0) and (iy < H) and (Src[iy, ix] != 0),
                    T.uint8(1),
                    T.uint8(0),
                )
            for ty, tx in T.Parallel(by, bx):
                x = gx * bx + tx
                y = gy * by + ty
                if x < W and y < H:
                    sx = tx + 1
                    sy = ty + 1
                    if smem[sy, sx] != 0:
                        m = (
                            T.Cast("uint8", smem[sy, sx + 1])
                            | (T.Cast("uint8", smem[sy - 1, sx + 1]) << 1)
                            | (T.Cast("uint8", smem[sy - 1, sx]) << 2)
                            | (T.Cast("uint8", smem[sy - 1, sx - 1]) << 3)
                            | (T.Cast("uint8", smem[sy, sx - 1]) << 4)
                            | (T.Cast("uint8", smem[sy + 1, sx - 1]) << 5)
                            | (T.Cast("uint8", smem[sy + 1, sx]) << 6)
                            | (T.Cast("uint8", smem[sy + 1, sx + 1]) << 7)
                        )
                        NbMask[y, x] = m
                        idx = y * W + x
                        if smem[sy, sx - 1] == 0:
                            pos = T.atomic_add(CandCount[0], 1, return_prev=True)
                            CandKeys[pos] = idx << 1
                        if (smem[sy, sx + 1] == 0) and (m != 0):
                            pos = T.atomic_add(CandCount[0], 1, return_prev=True)
                            CandKeys[pos] = (idx << 1) | 1
                    else:
                        NbMask[y, x] = T.uint8(0)

    return main


@tilelang.jit
def classify_boundary_v2_warp_dyn_tl(bx: int = 32, by: int = 8):
    """Optimized Kernel 1 (T.dynamic H/W + 2D shared-halo + warp-aggregated T.ballot_sync/T.popcount/T.shfl_sync)."""
    H = T.dynamic("H")
    W = T.dynamic("W")
    threads = bx * by
    smem_w = bx + 2
    smem_h = by + 2
    total_loads = smem_w * smem_h
    load_steps = (total_loads + threads - 1) // threads

    @T.prim_func
    def main(
        Src: T.Tensor((H, W), "uint8"),
        NbMask: T.Tensor((H, W), "uint8"),
        CandKeys: T.Tensor((2 * H * W,), "int32"),
        CandCount: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=threads) as (gx, gy):
            smem = T.alloc_shared((smem_h, smem_w), "uint8")
            base_arr = T.alloc_local((1,), "int32")

            if (gx * bx >= 1) and ((gx + 1) * bx + 1 <= W) and (gy * by >= 1) and ((gy + 1) * by + 1 <= H):
                for s in T.serial(load_steps):
                    for tid in T.Parallel(threads):
                        i = s * threads + tid
                        if i < total_loads:
                            sy = i // smem_w
                            sx = i % smem_w
                            smem[sy, sx] = T.if_then_else(Src[gy * by + sy - 1, gx * bx + sx - 1] != 0, T.uint8(1), T.uint8(0))
            else:
                for s in T.serial(load_steps):
                    for tid in T.Parallel(threads):
                        i = s * threads + tid
                        if i < total_loads:
                            sy = i // smem_w
                            sx = i % smem_w
                            iy = gy * by + sy - 1
                            ix = gx * bx + sx - 1
                            if (ix >= 0) and (ix < W) and (iy >= 0) and (iy < H):
                                smem[sy, sx] = T.if_then_else(Src[iy, ix] != 0, T.uint8(1), T.uint8(0))
                            else:
                                smem[sy, sx] = T.uint8(0)

            for tid in T.Parallel(threads):
                ty = tid // bx
                tx = tid % bx
                x = gx * bx + tx
                y = gy * by + ty
                lane = tid % 32
                sx = tx + 1
                sy = ty + 1

                is_fg = (x < W) and (y < H) and (smem[sy, sx] != 0)
                m = T.if_then_else(
                    is_fg,
                    T.Cast("uint8", smem[sy, sx + 1])
                    | (T.Cast("uint8", smem[sy - 1, sx + 1]) << 1)
                    | (T.Cast("uint8", smem[sy - 1, sx]) << 2)
                    | (T.Cast("uint8", smem[sy - 1, sx - 1]) << 3)
                    | (T.Cast("uint8", smem[sy, sx - 1]) << 4)
                    | (T.Cast("uint8", smem[sy + 1, sx - 1]) << 5)
                    | (T.Cast("uint8", smem[sy + 1, sx]) << 6)
                    | (T.Cast("uint8", smem[sy + 1, sx + 1]) << 7),
                    T.uint8(0),
                )
                if x < W and y < H:
                    NbMask[y, x] = m

                has_outer = is_fg and (smem[sy, sx - 1] == 0)
                has_hole = is_fg and (smem[sy, sx + 1] == 0) and (m != 0)

                outer_mask = T.Cast("uint32", T.ballot_sync(T.if_then_else(has_outer, 1, 0)))
                hole_mask = T.Cast("uint32", T.ballot_sync(T.if_then_else(has_hole, 1, 0)))
                outer_cnt = T.popcount(outer_mask)
                total_w = outer_cnt + T.popcount(hole_mask)

                if total_w > 0:
                    base_arr[0] = 0
                    if lane == 0:
                        base_arr[0] = T.atomic_add(CandCount[0], total_w, return_prev=True)
                    warp_base = T.shfl_sync(base_arr[0], 0)

                    lt_mask = (T.uint32(1) << lane) - T.uint32(1)
                    idx = y * W + x
                    if has_outer:
                        CandKeys[warp_base + T.popcount(outer_mask & lt_mask)] = idx << 1
                    if has_hole:
                        CandKeys[warp_base + outer_cnt + T.popcount(hole_mask & lt_mask)] = (idx << 1) | 1

    return main


@tilelang.jit
def find_direct_border_warp_tl(H: int, W: int, num_cands_max: int, fast_cap: int = 352, threads: int = 128):
    """Pass 2a short-contour Moore-tracing kernel in TileLang using T.While + shared LUT."""
    @T.prim_func
    def main(
        CandKeys: T.Tensor((num_cands_max,), "int32"),
        NbMask: T.Tensor((H, W), "uint8"),
        NextDir: T.Tensor((2048,), "uint8"),
        Dx: T.Tensor((8,), "int32"),
        Dy: T.Tensor((8,), "int32"),
        NumCands: T.Tensor((1,), "int32"),
        CandAlive: T.Tensor((num_cands_max,), "uint8"),
        CandLenNone: T.Tensor((num_cands_max,), "int32"),
        CandLenSimple: T.Tensor((num_cands_max,), "int32"),
    ):
        with T.Kernel(T.ceildiv(num_cands_max, threads), threads=threads) as bx:
            s_lut = T.alloc_shared((2048,), "uint8")
            st_x = T.alloc_local((1,), "int32")
            st_y = T.alloc_local((1,), "int32")
            st_d = T.alloc_local((1,), "int32")
            st_step = T.alloc_local((1,), "int32")
            st_ln = T.alloc_local((1,), "int32")
            st_ls = T.alloc_local((1,), "int32")
            st_prev_d = T.alloc_local((1,), "int32")
            st_alive = T.alloc_local((1,), "int32")

            steps_lut = 2048 // threads
            for s in T.serial(steps_lut):
                for tid in T.Parallel(threads):
                    s_lut[s * threads + tid] = NextDir[s * threads + tid]

            for tid in T.Parallel(threads):
                gid = bx * threads + tid
                nc = NumCands[0]
                if gid < nc:
                    key0 = CandKeys[gid]
                    idx0 = key0 >> 1
                    is_hole = key0 & 1
                    x0 = idx0 % W
                    y0 = idx0 // W
                    m0 = NbMask[y0, x0]
                    if m0 == 0:
                        CandLenNone[gid] = 1
                        CandLenSimple[gid] = 1
                        CandAlive[gid] = 1
                    else:
                        s0 = T.if_then_else(is_hole != 0, 0, 4)
                        d0 = T.Cast("int32", s_lut[T.Cast("int32", m0) * 8 + ((s0 + 1) & 7)])
                        first_x = x0 + Dx[d0]
                        first_y = y0 + Dy[d0]

                        st_x[0] = first_x
                        st_y[0] = first_y
                        st_d[0] = d0
                        st_step[0] = 0
                        st_ln[0] = 1
                        st_ls[0] = 0
                        st_prev_d[0] = -1
                        st_alive[0] = 2

                        with T.While(st_step[0] < fast_cap and st_alive[0] == 2):
                            cx = st_x[0]
                            cy = st_y[0]
                            cd = st_d[0]
                            cm = T.Cast("int32", NbMask[cy, cx])
                            ss = (cd + 5) & 7
                            dn = T.Cast("int32", s_lut[cm * 8 + ss])
                            nx = cx + Dx[dn]
                            ny = cy + Dy[dn]
                            if cx == x0 and cy == y0 and nx == first_x and ny == first_y:
                                if cd != d0:
                                    st_ls[0] += 1
                                CandLenNone[gid] = st_ln[0]
                                CandLenSimple[gid] = T.max(1, st_ls[0])
                                CandAlive[gid] = 1
                                st_alive[0] = 1
                            else:
                                st_ln[0] += 1
                                if dn != st_prev_d[0]:
                                    st_ls[0] += 1
                                    st_prev_d[0] = dn
                                st_x[0] = nx
                                st_y[0] = ny
                                st_d[0] = dn
                                st_step[0] += 1

                        if st_alive[0] == 2:
                            CandAlive[gid] = 2

    return main


def make_pointer_jump_hybrid_kernel(N: int, threads: int = 256):
    """Demonstrates embedding raw CUDA pointer-jumping via T.CUDASourceCodeKernel inside TileLang."""
    cuda_src = f"""
#include <stdint.h>
extern "C" __global__ void main_kernel(
    int32_t* __restrict__ A_next_in,
    int32_t* __restrict__ B_next_out,
    int32_t* __restrict__ C_rank_in,
    int32_t* __restrict__ D_rank_out
) {{
    const int tid = static_cast<int>(blockIdx.x) * {threads} + static_cast<int>(threadIdx.x);
    if (tid >= {N}) return;
    int32_t p = A_next_in[tid];
    int32_t r = C_rank_in[tid];
    if (p >= 0) {{
        r += C_rank_in[p];
        p = A_next_in[p];
    }}
    B_next_out[tid] = p;
    D_rank_out[tid] = r;
}}
"""

    @tilelang.jit
    def hybrid_jump():
        @T.prim_func
        def main(
            A_next_in: T.Tensor((N,), "int32"),
            B_next_out: T.Tensor((N,), "int32"),
            C_rank_in: T.Tensor((N,), "int32"),
            D_rank_out: T.Tensor((N,), "int32"),
        ):
            T.CUDASourceCodeKernel(
                T.ceildiv(N, threads),
                threads=threads,
                source_code_or_path=cuda_src,
                entry_name="main_kernel",
            )

        return main

    return hybrid_jump()


def build_moore_luts():
    dx = torch.tensor([1, 1, 0, -1, -1, -1, 0, 1], dtype=torch.int32, device="cuda")
    dy = torch.tensor([0, -1, -1, -1, 0, 1, 1, 1], dtype=torch.int32, device="cuda")
    lut = np.full(256 * 8, 255, dtype=np.uint8)
    for m in range(1, 256):
        for ss in range(8):
            for k in range(8):
                d = (ss + k) & 7
                if (m >> d) & 1:
                    lut[m * 8 + ss] = d
                    break
    return dx, dy, torch.from_numpy(lut).cuda().contiguous()
