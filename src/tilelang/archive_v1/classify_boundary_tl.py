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


@tilelang.jit
def classify_boundary_tl(H: int, W: int, bx: int = 32, by: int = 8):
    """
    TileLang implementation of find_contours.cu Kernel 1 (dense 2D shared-halo boundary mask + atomic cand emission).
    Note: TileLang has no warp __ballot_sync/__popc intrinsic, so compaction falls back to scalar atomic_add.
    Pass 2a (variable-length Moore trace) & Pass 2b (E_long 5^k pointer jumping) cannot be expressed as affine Tiles.
    """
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
                        e = T.Cast("uint8", smem[sy, sx + 1])
                        ne = T.Cast("uint8", smem[sy - 1, sx + 1])
                        n = T.Cast("uint8", smem[sy - 1, sx])
                        nw = T.Cast("uint8", smem[sy - 1, sx - 1])
                        w = T.Cast("uint8", smem[sy, sx - 1])
                        sw = T.Cast("uint8", smem[sy + 1, sx - 1])
                        s = T.Cast("uint8", smem[sy + 1, sx])
                        se = T.Cast("uint8", smem[sy + 1, sx + 1])
                        m = e | (ne << 1) | (n << 2) | (nw << 3) | (w << 4) | (sw << 5) | (s << 6) | (se << 7)
                        NbMask[y, x] = m
                        idx = y * W + x
                        if w == 0:
                            pos = T.atomic_add(CandCount[0], 1, return_prev=True)
                            CandKeys[pos] = idx << 1
                        if (e == 0) and (m != 0):
                            pos = T.atomic_add(CandCount[0], 1, return_prev=True)
                            CandKeys[pos] = (idx << 1) | 1
                    else:
                        NbMask[y, x] = T.uint8(0)

    return main


def main():
    fc_lib = load_cuda_baseline("find-contours", "find_contours.cu", "find_contours_cuda_base")
    fc_loc = count_code_lines(Path(__file__).resolve().parents[2] / "cuda" / "find-contours" / "find_contours.cu")
    print(f"[INFO] Full find_contours.cu LoC: {fc_loc} (only Kernel 1 ~70 lines is 2D Tile-friendly)")

    for H, W in [(1024, 1024), (4096, 4096)]:
        print("-" * 85)
        print(f"find-contours Kernel 1 (classify_boundary) Pilot: H={H}, W={W}")

        t0 = time.perf_counter()
        cb_tl = classify_boundary_tl(H, W)
        jit_s = time.perf_counter() - t0
        if H == 1024:
            print(f"[JIT] TileLang compile classify_boundary: {jit_s:.3f}s")

        rng = np.random.default_rng(42)
        if H == 1024:
            # Dense70 stress test for atomic contention
            img_np = (rng.random((H, W)) > 0.7).astype(np.uint8) * 255
        else:
            img_np = np.zeros((H, W), dtype=np.uint8)
            for _ in range(250):
                cv2.circle(img_np, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(12, 90)), 255, -1)

        src = torch.from_numpy(img_np).cuda().contiguous()
        nb_mask = torch.empty((H, W), dtype=torch.uint8, device="cuda")
        cand_keys = torch.empty((2 * H * W,), dtype=torch.int32, device="cuda")
        cand_cnt = torch.zeros((1,), dtype=torch.int32, device="cuda")

        def run_tl_k1(x):
            cand_cnt.zero_()
            cb_tl(x, nb_mask, cand_keys, cand_cnt)
            return cand_cnt

        iters = 200 if H <= 1024 else 100
        _, ms_tl_k1 = bench_op(run_tl_k1, src, warmup=20, iters=iters)
        tl_cands = int(cand_cnt.item())

        # Full end-to-end native CUDA find_contours (Kernel 1 + Pass 2a/2b + Kernel 3 + Parent + DFS + Kernel 4)
        _, ms_cuda_full_tree = bench_op(fc_lib.find_contours, src, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE, warmup=10, iters=50)
        _, ms_cuda_full_list = bench_op(fc_lib.find_contours, src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, warmup=10, iters=50)

        print(
            f"  TL-Py Kernel1 ONLY: {ms_tl_k1:.4f}ms (cands={tl_cands}) | "
            f"Native CUDA FULL find_contours (all 4+ stages): LIST={ms_cuda_full_list:.4f}ms, TREE={ms_cuda_full_tree:.4f}ms"
        )


if __name__ == "__main__":
    main()
