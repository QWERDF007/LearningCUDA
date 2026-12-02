import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpp_loader import get_cpp_hosts  # noqa: E402

from bench_utils import bench_op, compute_accuracy_info, export_tl_so, load_cuda_baseline
from find_contours import (
    build_moore_luts,
    classify_boundary_v2_warp_dyn_tl,
    find_direct_border_warp_tl,
    make_pointer_jump_hybrid_kernel,
)

import cv2
import numpy as np
import torch

torch.set_grad_enabled(False)


def main():
    cpp = get_cpp_hosts()
    fc_lib = load_cuda_baseline("find-contours", "find_contours.cu", "find_contours_cuda_cpp_base")

    cb_v2 = classify_boundary_v2_warp_dyn_tl(bx=32, by=8)
    so_k1 = export_tl_so(cb_v2, "cpp_fc_k1_v2")
    dx_t, dy_t, next_dir_t = build_moore_luts()

    N_jump = 16384
    pj_kernel = make_pointer_jump_hybrid_kernel(N_jump)
    so_jump = export_tl_so(pj_kernel, "cpp_fc_jump_hybrid")
    next_in = torch.arange(N_jump, dtype=torch.int32, device="cuda") + 1
    next_in[-1] = -1
    rank_in = torch.ones((N_jump,), dtype=torch.int32, device="cuda")
    next_out = torch.empty_like(next_in)
    rank_out = torch.empty_like(rank_in)
    cpp.cpp_find_contours_jump(so_jump, next_in, next_out, rank_in, rank_out)
    assert int(next_out[0].item()) == 2 and int(rank_out[0].item()) == 2 and int(rank_out[-1].item()) == 1
    print(f"  [TL-C++-B CUDASourceCodeKernel PointerJump N={N_jump}] verified exact")

    for H, W in [(1024, 1024), (4096, 4096)]:
        print("-" * 95)
        print(f"find-contours TileLang-C++ Example: H={H}, W={W}")

        rng = np.random.default_rng(42)
        if H == 1024:
            img_np = (rng.random((H, W)) > 0.7).astype(np.uint8) * 255
        else:
            img_np = np.zeros((H, W), dtype=np.uint8)
            for _ in range(250):
                cv2.circle(img_np, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(12, 90)), 255, -1)

        src = torch.from_numpy(img_np).cuda().contiguous()
        nb_py = torch.empty((H, W), dtype=torch.uint8, device="cuda")
        ck_py = torch.empty((2 * H * W,), dtype=torch.int32, device="cuda")
        cnt_py = torch.zeros((1,), dtype=torch.int32, device="cuda")

        nb_b = torch.empty_like(nb_py)
        ck_b = torch.empty_like(ck_py)
        cnt_b = torch.zeros_like(cnt_py)

        iters = 200 if H <= 1024 else 100
        _, ms_py = bench_op(lambda x: (cnt_py.zero_(), cb_v2(x, nb_py, ck_py, cnt_py)), src, warmup=20, iters=iters)
        _, ms_b = bench_op(cpp.cpp_find_contours_k1, so_k1, src, nb_b, ck_b, cnt_b, warmup=20, iters=iters)

        n_py, n_b = int(cnt_py.item()), int(cnt_b.item())
        assert n_py == n_b
        assert torch.equal(torch.sort(ck_py[:n_py])[0], torch.sort(ck_b[:n_b])[0])
        mask_acc = compute_accuracy_info(nb_b.cpu().numpy(), nb_py.cpu().numpy())

        p2a_k = find_direct_border_warp_tl(H, W, max(128, n_b))
        so_p2a = export_tl_so(p2a_k, f"cpp_fc_p2a_{H}x{W}")
        cand_alive = torch.empty((max(128, n_b),), dtype=torch.uint8, device="cuda")
        cand_ln = torch.empty((max(128, n_b),), dtype=torch.int32, device="cuda")
        cand_ls = torch.empty((max(128, n_b),), dtype=torch.int32, device="cuda")
        _, ms_p2a_b = bench_op(
            cpp.cpp_find_contours_p2a,
            so_p2a,
            ck_b[:max(128, n_b)],
            nb_b,
            next_dir_t,
            dx_t,
            dy_t,
            cnt_b,
            cand_alive,
            cand_ln,
            cand_ls,
            warmup=10,
            iters=50,
        )

        _, ms_cuda_list = bench_op(fc_lib.find_contours, src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, warmup=10, iters=50)
        print(
            f"  K1 TL-Py: {ms_py:.4f}ms | K1 TL-C++-B (tvm_ffi): {ms_b:.4f}ms (cands={n_b}, mask={mask_acc}, keys=exact) | "
            f"Pass2a C++-B: {ms_p2a_b:.4f}ms | CUDA FULL LIST: {ms_cuda_list:.4f}ms"
        )


if __name__ == "__main__":
    main()
