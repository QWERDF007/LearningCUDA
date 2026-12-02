import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

file = Path(__file__)
import sys
sys.path.append(str(file.parent.parent.parent / "common"))
from helper import compute_accuracy_info

sources = [
    str(file.parent / "find_contours.cu")
]

extra_include_paths = [
    str(file.parent.parent.parent / "common")
]

lib = load(
    name="find_contours_lib",
    sources=sources,
    extra_include_paths=extra_include_paths,
    extra_cuda_cflags=[
        "-O3",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
    ],
    extra_cflags=["-std=c++17"],
)


def cuda_find_contours(src_cuda: torch.Tensor, mode: int, method: int):
    pts, offsets, hier = lib.find_contours(src_cuda, mode, method)
    pts_np = pts.cpu().numpy()
    off_np = offsets.numpy()
    hier_np = hier.numpy()
    contours = [pts_np[off_np[i]:off_np[i + 1]].reshape(-1, 1, 2) for i in range(len(off_np) - 1)]
    hier_cv = hier_np.reshape(1, -1, 4) if len(off_np) > 1 else None
    return contours, hier_cv


def check_exact_vs_opencv(img_np: np.ndarray, mode: int, method: int, tag: str = "") -> bool:
    src_cuda = torch.from_numpy(img_np).cuda().contiguous()
    cu_c, cu_h = cuda_find_contours(src_cuda, mode, method)
    cv_c, cv_h = cv2.findContours(img_np, mode, method)

    if len(cu_c) != len(cv_c):
        raise AssertionError(f"[{tag}] contour count mismatch: cuda={len(cu_c)} vs cv={len(cv_c)}")
    for i, (a, b) in enumerate(zip(cu_c, cv_c)):
        if not np.array_equal(a, b):
            raise AssertionError(f"[{tag}] contour[{i}] points mismatch:\ncuda={a.reshape(-1,2).tolist()}\ncv={b.reshape(-1,2).tolist()}")
    if (cu_h is None) != (cv_h is None):
        raise AssertionError(f"[{tag}] hierarchy None mismatch: cuda={cu_h is None} vs cv={cv_h is None}")
    if cu_h is not None and not np.array_equal(cu_h, cv_h):
        raise AssertionError(f"[{tag}] hierarchy mismatch:\ncuda={cu_h}\ncv={cv_h}")
    return True


def run_edge_and_random_verification():
    edge_cases = {
        "empty": np.zeros((16, 16), np.uint8),
        "full": np.ones((16, 16), np.uint8) * 255,
        "1px": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.uint8),
        "hbar": np.array([[0, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 0, 0]], np.uint8),
        "vbar": np.array([[0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0]], np.uint8),
        "donut": np.array([
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ], np.uint8),
        "2holes": np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 0, 0, 1, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ], np.uint8),
        "diag_saddle": np.array([
            [1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 0, 1, 1, 1],
            [1, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ], np.uint8),
        "diag_corner_drop": np.array([
            [1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ], np.uint8),
        "nested4": (() if False else (lambda a: (
            a.__setitem__((slice(1, 14), slice(1, 14)), 1),
            a.__setitem__((slice(3, 12), slice(3, 12)), 0),
            a.__setitem__((slice(5, 10), slice(5, 10)), 1),
            a.__setitem__((slice(7, 8), slice(7, 8)), 0),
            a
        )[-1])(np.zeros((15, 15), np.uint8))),
        "long_spiral": (() if False else (lambda a: (
            cv2.circle(a, (256, 256), 220, 255, 12),
            cv2.circle(a, (256, 256), 150, 255, 8),
            a
        )[-1])(np.zeros((512, 512), np.uint8))),
    }

    modes = [
        ("RETR_EXTERNAL", cv2.RETR_EXTERNAL),
        ("RETR_LIST", cv2.RETR_LIST),
        ("RETR_CCOMP", cv2.RETR_CCOMP),
        ("RETR_TREE", cv2.RETR_TREE),
    ]
    methods = [
        ("CHAIN_APPROX_NONE", cv2.CHAIN_APPROX_NONE),
        ("CHAIN_APPROX_SIMPLE", cv2.CHAIN_APPROX_SIMPLE),
    ]

    for name, img in edge_cases.items():
        for mname, mode in modes:
            for mtname, method in methods:
                check_exact_vs_opencv(img, mode, method, f"{name}/{mname}/{mtname}")

    rng = np.random.default_rng(2025)
    for trial in range(100):
        H = int(rng.integers(4, 33))
        W = int(rng.integers(4, 33))
        p = float(rng.uniform(0.25, 0.75))
        img = (rng.random((H, W)) > p).astype(np.uint8) * 255
        for mname, mode in modes:
            for mtname, method in methods:
                check_exact_vs_opencv(img, mode, method, f"rand{trial}({H}x{W})/{mname}/{mtname}")

    print("[PASS] Edge cases (10x8=80) + 100 random dense matrices (100x8=800) 100% bit-exact vs cv2.findContours!")


def run_benchmark(img_np: np.ndarray, mode: int, method: int, tag: str, warmup: int = 10, iters: int = 100):
    src_cuda = torch.from_numpy(img_np).cuda().contiguous()
    for _ in range(warmup):
        lib.find_contours(src_cuda, mode, method)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(iters):
        pts, offsets, hier = lib.find_contours(src_cuda, mode, method)
    torch.cuda.synchronize()
    t1 = time.time()
    gpu_ms = (t1 - t0) * 1000.0 / iters

    # OpenCV CPU baseline
    cv_iters = max(5, min(iters, 20))
    t2 = time.time()
    for _ in range(cv_iters):
        cv_c, cv_h = cv2.findContours(img_np, mode, method)
    t3 = time.time()
    cv_ms = (t3 - t2) * 1000.0 / cv_iters

    # Exact verification on this benchmark input
    cu_c, cu_h = cuda_find_contours(src_cuda, mode, method)
    assert len(cu_c) == len(cv_c), f"{tag}: count {len(cu_c)} != {len(cv_c)}"
    pts_mismatch = sum(1 for a, b in zip(cu_c, cv_c) if not np.array_equal(a, b))
    hier_match = (cu_h is None and cv_h is None) or (cu_h is not None and cv_h is not None and np.array_equal(cu_h, cv_h))
    assert pts_mismatch == 0 and hier_match, f"{tag}: pts_mismatch={pts_mismatch}, hier_match={hier_match}"

    acc_info = compute_accuracy_info(
        cu_h if cu_h is not None else np.zeros((0,), np.int32),
        cv_h if cv_h is not None else np.zeros((0,), np.int32),
    )
    speedup = cv_ms / gpu_ms if gpu_ms > 0 else 0.0
    print(
        f"{tag:>32}: {acc_info}, contours: {len(cu_c):>6d}, pts: {pts.size(0):>7d}, "
        f"iters: {iters}, gpu_avg: {gpu_ms:.4f}ms, cv_avg: {cv_ms:.4f}ms, speedup: {speedup:.2f}x"
    )


if __name__ == "__main__":
    run_edge_and_random_verification()

    rng = np.random.default_rng(42)
    configs = [
        (1024, 1024, "blobs"),
        (1024, 1024, "dense70"),
        (2048, 2048, "blobs"),
        (4096, 4096, "blobs"),
    ]
    for H, W, kind in configs:
        print("-" * 85)
        print(" " * 35 + f"H={H}, W={W}, kind={kind}")
        img = np.zeros((H, W), dtype=np.uint8)
        if kind == "blobs":
            for _ in range(250):
                cx = int(rng.integers(0, W))
                cy = int(rng.integers(0, H))
                r = int(rng.integers(12, 90))
                val = 255 if rng.random() > 0.25 else 0
                cv2.circle(img, (cx, cy), r, val, -1)
        else:
            img = (rng.random((H, W)) > 0.7).astype(np.uint8) * 255

        iters = 20 if kind == "dense70" else 100
        for mname, mode in [("RETR_LIST", cv2.RETR_LIST), ("RETR_TREE", cv2.RETR_TREE), ("RETR_CCOMP", cv2.RETR_CCOMP), ("RETR_EXTERNAL", cv2.RETR_EXTERNAL)]:
            for mtname, method in [("SIMPLE", cv2.CHAIN_APPROX_SIMPLE), ("NONE", cv2.CHAIN_APPROX_NONE)]:
                run_benchmark(img, mode, method, f"{mname}_{mtname}", warmup=5, iters=iters)
