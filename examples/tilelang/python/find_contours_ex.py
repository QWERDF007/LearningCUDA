import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "tilelang"))
from bench_utils import bench_op, compute_accuracy_info, inspect_codegen, load_cuda_baseline
from find_contours import (
    build_moore_luts,
    classify_boundary_v1_atomic_tl,
    classify_boundary_v2_warp_dyn_tl,
    find_direct_border_warp_tl,
    make_pointer_jump_hybrid_kernel,
)

import cv2
import numpy as np
import torch

torch.set_grad_enabled(False)


def main():
    fc_lib = load_cuda_baseline("find-contours", "find_contours.cu", "find_contours_cuda_py_base")

    t0 = time.perf_counter()
    cb_v2 = classify_boundary_v2_warp_dyn_tl(bx=32, by=8)
    print(f"[Dynamic JIT] classify_boundary_v2 (H/W dynamic + ballot/popc/shfl) compiled in {time.perf_counter() - t0:.3f}s")
    inspect_codegen(cb_v2, "classify_boundary_v2_warp")

    dx_t, dy_t, next_dir_t = build_moore_luts()

    N_jump = 16384
    pj_kernel = make_pointer_jump_hybrid_kernel(N_jump)
    inspect_codegen(pj_kernel, "e_long_cudasource_hybrid")
    next_in = torch.arange(N_jump, dtype=torch.int32, device="cuda") + 1
    next_in[-1] = -1
    rank_in = torch.ones((N_jump,), dtype=torch.int32, device="cuda")
    next_out = torch.empty_like(next_in)
    rank_out = torch.empty_like(rank_in)
    pj_kernel(next_in, next_out, rank_in, rank_out)
    assert int(next_out[0].item()) == 2 and int(rank_out[0].item()) == 2 and int(rank_out[-1].item()) == 1
    print(f"  [T.CUDASourceCodeKernel PointerJump N={N_jump}] verified exact (next[0]=2, rank[0]=2)")

    for H, W in [(1024, 1024), (4096, 4096)]:
        print("-" * 95)
        print(f"find-contours TileLang-Python Example: H={H}, W={W}")

        rng = np.random.default_rng(42)
        if H == 1024:
            img_np = (rng.random((H, W)) > 0.7).astype(np.uint8) * 255
        else:
            img_np = np.zeros((H, W), dtype=np.uint8)
            for _ in range(250):
                cv2.circle(img_np, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(12, 90)), 255, -1)

        src = torch.from_numpy(img_np).cuda().contiguous()
        cb_v1 = classify_boundary_v1_atomic_tl(H, W)

        nb1 = torch.empty((H, W), dtype=torch.uint8, device="cuda")
        ck1 = torch.empty((2 * H * W,), dtype=torch.int32, device="cuda")
        cnt1 = torch.zeros((1,), dtype=torch.int32, device="cuda")

        nb2 = torch.empty((H, W), dtype=torch.uint8, device="cuda")
        ck2 = torch.empty((2 * H * W,), dtype=torch.int32, device="cuda")
        cnt2 = torch.zeros((1,), dtype=torch.int32, device="cuda")

        iters = 200 if H <= 1024 else 100
        _, ms_v1 = bench_op(lambda x: (cnt1.zero_(), cb_v1(x, nb1, ck1, cnt1)), src, warmup=20, iters=iters)
        _, ms_v2 = bench_op(lambda x: (cnt2.zero_(), cb_v2(x, nb2, ck2, cnt2)), src, warmup=20, iters=iters)

        n1, n2 = int(cnt1.item()), int(cnt2.item())
        assert n1 == n2, f"Candidate count mismatch: {n1} vs {n2}"
        assert torch.equal(torch.sort(ck1[:n1])[0], torch.sort(ck2[:n2])[0])
        mask_acc = compute_accuracy_info(nb2.cpu().numpy(), nb1.cpu().numpy())

        p2a_k = find_direct_border_warp_tl(H, W, max(128, n2))
        if H == 1024:
            inspect_codegen(p2a_k, "pass2a_moore_TWhile")
        cand_alive = torch.empty((max(128, n2),), dtype=torch.uint8, device="cuda")
        cand_ln = torch.empty((max(128, n2),), dtype=torch.int32, device="cuda")
        cand_ls = torch.empty((max(128, n2),), dtype=torch.int32, device="cuda")
        _, ms_p2a = bench_op(
            p2a_k, ck2[:max(128, n2)], nb2, next_dir_t, dx_t, dy_t, cnt2, cand_alive, cand_ln, cand_ls,
            warmup=10, iters=50,
        )
        n_short = int((cand_alive[:n2] == 1).sum().item())
        n_long = int((cand_alive[:n2] == 2).sum().item())

        _, ms_cuda_list = bench_op(fc_lib.find_contours, src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, warmup=10, iters=50)
        _, ms_cuda_tree = bench_op(fc_lib.find_contours, src, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE, warmup=10, iters=50)
        print(
            f"  K1 v1 (atomic): {ms_v1:.4f}ms | K1 v2 (ballot+popc+shfl, dyn): {ms_v2:.4f}ms "
            f"[v1/v2={ms_v1/ms_v2:.2f}x, cands={n2}, mask={mask_acc}, keys=exact]"
        )
        print(
            f"  TL Pass2a (T.While Moore trace): {ms_p2a:.4f}ms (short={n_short}, long={n_long}) | "
            f"CUDA FULL (all stages): LIST={ms_cuda_list:.4f}ms, TREE={ms_cuda_tree:.4f}ms"
        )


if __name__ == "__main__":
    main()
