import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import (
    bench_op,
    compile_cpp_torch_ext,
    compile_cubin_from_tl_source,
    compute_accuracy_info,
    count_code_lines,
    load_cuda_baseline,
)

import cv2
import torch
import tilelang
import tilelang.language as T

torch.set_grad_enabled(False)


def _reflect101(coord, size):
    res = T.if_then_else(coord < 0, -coord, coord)
    res = T.if_then_else(res >= size, 2 * size - res - 2, res)
    return res


@tilelang.jit
def blur_h_tl(H: int, W: int, CH: int, ksz: int, in_dtype: str, cal_dtype: str, bx: int = 32, by: int = 8):
    half_w = ksz // 2

    @T.prim_func
    def main(
        Src: T.Tensor((H, W, CH), in_dtype),
        Tmp: T.Tensor((H, W, CH), cal_dtype),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=bx * by) as (gx, gy):
            sums = T.alloc_local((CH,), cal_dtype)
            for tid in T.Parallel(bx * by):
                x = gx * bx + (tid % bx)
                y = gy * by + (tid // bx)
                if x < W and y < H:
                    for ch in T.serial(CH):
                        sums[ch] = T.Cast(cal_dtype, 0)
                    if (x >= half_w) and (x < W - half_w):
                        for kx in T.serial(-half_w, half_w + 1):
                            for ch in T.serial(CH):
                                sums[ch] += T.Cast(cal_dtype, Src[y, x + kx, ch])
                    else:
                        for kx in T.serial(-half_w, half_w + 1):
                            xx = _reflect101(x + kx, W)
                            for ch in T.serial(CH):
                                sums[ch] += T.Cast(cal_dtype, Src[y, xx, ch])
                    for ch in T.serial(CH):
                        Tmp[y, x, ch] = sums[ch]

    return main


@tilelang.jit
def blur_v_tl(H: int, W: int, CH: int, ksz: int, out_dtype: str, cal_dtype: str, bx: int = 32, by: int = 8):
    half_h = ksz // 2
    inv_area = 1.0 / float(ksz * ksz)

    @T.prim_func
    def main(
        Tmp: T.Tensor((H, W, CH), cal_dtype),
        Dst: T.Tensor((H, W, CH), out_dtype),
    ):
        with T.Kernel(T.ceildiv(W, bx), T.ceildiv(H, by), threads=bx * by) as (gx, gy):
            sums = T.alloc_local((CH,), cal_dtype)
            for tid in T.Parallel(bx * by):
                x = gx * bx + (tid % bx)
                y = gy * by + (tid // bx)
                if x < W and y < H:
                    for ch in T.serial(CH):
                        sums[ch] = T.Cast(cal_dtype, 0)
                    if (y >= half_h) and (y < H - half_h):
                        for ky in T.serial(-half_h, half_h + 1):
                            for ch in T.serial(CH):
                                sums[ch] += Tmp[y + ky, x, ch]
                    else:
                        for ky in T.serial(-half_h, half_h + 1):
                            yy = _reflect101(y + ky, H)
                            for ch in T.serial(CH):
                                sums[ch] += Tmp[yy, x, ch]
                    for ch in T.serial(CH):
                        val_f = T.Cast("float32", sums[ch]) * T.float32(inv_area)
                        if out_dtype == "uint8":
                            iv = T.Cast("int32", T.round(val_f))
                            Dst[y, x, ch] = T.Cast("uint8", T.max(0, T.min(255, iv)))
                        else:
                            Dst[y, x, ch] = val_f

    return main


def build_cpp_a_blur(kh_src: str, kv_src: str):
    tl_inc = tilelang.env.TILELANG_TEMPLATE_PATH
    cutlass_inc = tilelang.env.CUTLASS_INCLUDE_DIR
    cu_h = Path("/tmp/tilelang_cache/tl_blur_h.cu")
    cu_v = Path("/tmp/tilelang_cache/tl_blur_v.cu")
    cu_h.write_text(kh_src)
    cu_v.write_text(kv_src)
    t0 = time.perf_counter()
    cubin_h = compile_cubin_from_tl_source("tl_blur_h", cu_h, [tl_inc, cutlass_inc])
    cubin_v = compile_cubin_from_tl_source("tl_blur_v", cu_v, [tl_inc, cutlass_inc])

    cpp_code = """#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <unordered_map>

static CUfunction get_fn(const std::string& p) {
    static std::unordered_map<std::string, CUfunction> m;
    auto it = m.find(p);
    if (it != m.end()) return it->second;
    CUmodule mod; CUfunction fn;
    TORCH_CHECK(cuModuleLoad(&mod, p.c_str()) == CUDA_SUCCESS);
    TORCH_CHECK(cuModuleGetFunction(&fn, mod, "main_kernel") == CUDA_SUCCESS);
    m.emplace(p, fn);
    return fn;
}

static inline unsigned divUp(unsigned a, unsigned b) { return (a + b - 1) / b; }

void blur_cpp_a_run(const std::string& ch_p, const std::string& cv_p,
                    torch::Tensor src, torch::Tensor tmp, torch::Tensor dst) {
    unsigned H = src.size(0), W = src.size(1);
    CUstream st = c10::cuda::getCurrentCUDAStream().stream();
    void* ps = src.data_ptr(); void* pt = tmp.data_ptr(); void* pd = dst.data_ptr();
    void* args_h[] = {&ps, &pt};
    void* args_v[] = {&pd, &pt}; // Note: TileLang lower sorted args as (Dst, Tmp) alphabetically!
    cuLaunchKernel(get_fn(ch_p), divUp(W, 32), divUp(H, 8), 1, 256, 1, 1, 0, st, args_h, nullptr);
    cuLaunchKernel(get_fn(cv_p), divUp(W, 32), divUp(H, 8), 1, 256, 1, 1, 0, st, args_v, nullptr);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("blur_cpp_a_run", &blur_cpp_a_run); }
"""
    cpp_path = Path("/tmp/tilelang_cache/blur_tl_cpp_a.cpp")
    cpp_path.write_text(cpp_code)
    ext = compile_cpp_torch_ext("blur_tl_cpp_a_ext", cpp_path, extra_ldflags=["-L/usr/local/cuda-12.0/lib64/stubs", "-lcuda"])
    return ext, str(cubin_h), str(cubin_v), time.perf_counter() - t0


def main():
    cuda_lib = load_cuda_baseline("blur", "blur.cu", "blur_cuda_base")
    cuda_loc = count_code_lines(Path(__file__).resolve().parents[2] / "cuda" / "blur" / "blur.cu")
    print(f"[INFO] Native CUDA LoC: {cuda_loc} | TileLang Pilot LoC: {count_code_lines(Path(__file__))}")

    for H, W, ksz, CH in [(1024, 1024, 9, 3), (4096, 4096, 9, 3), (4096, 4096, 15, 1)]:
        print("-" * 95)
        print(f"blur Pilot: H={H}, W={W}, ksz={ksz}, CH={CH}")

        t0 = time.perf_counter()
        kh_u8 = blur_h_tl(H, W, CH, ksz, "uint8", "int32")
        kv_u8 = blur_v_tl(H, W, CH, ksz, "uint8", "int32")
        jit_u8_s = time.perf_counter() - t0

        kh_f32 = blur_h_tl(H, W, CH, ksz, "float32", "float32")
        kv_f32 = blur_v_tl(H, W, CH, ksz, "float32", "float32")

        src_u8 = torch.randint(0, 256, (H, W, CH) if CH > 1 else (H, W), dtype=torch.uint8, device="cuda")
        src_u8_3d = src_u8.view(H, W, CH)
        out_u8_cu = torch.empty_like(src_u8)
        tmp_i32 = torch.empty((H, W, CH) if CH > 1 else (H, W), dtype=torch.int32, device="cuda")
        expected_u8 = cv2.blur(src_u8.cpu().numpy(), (ksz, ksz))
        if CH == 1:
            expected_u8 = expected_u8[..., None]

        iters = 200 if H >= 4096 else 500
        _, ms_cu_u8 = bench_op(cuda_lib.blur_uint8_t, src_u8, ksz, out_u8_cu, tmp_i32, warmup=20, iters=iters)
        acc_cu_u8 = compute_accuracy_info(out_u8_cu.view(H, W, CH).cpu().numpy(), expected_u8)

        tmp_tl_i32 = tmp_i32.view(H, W, CH)
        out_u8_tl = torch.empty_like(src_u8_3d)

        def run_tl_u8(x):
            kh_u8(x, tmp_tl_i32)
            kv_u8(tmp_tl_i32, out_u8_tl)
            return out_u8_tl

        _, ms_tl_u8 = bench_op(run_tl_u8, src_u8_3d, warmup=20, iters=iters)
        acc_tl_u8 = compute_accuracy_info(out_u8_tl.cpu().numpy(), expected_u8)
        print(f"   u8 | jit={jit_u8_s:.2f}s | CUDA: {ms_cu_u8:.4f}ms ({acc_cu_u8}) | TL-Py: {ms_tl_u8:.4f}ms ({acc_tl_u8}) | CUDA/TL={ms_cu_u8/ms_tl_u8:.2f}x")

        if (H, W, ksz, CH) == (4096, 4096, 9, 3):
            ext, ch_p, cv_p, build_s = build_cpp_a_blur(kh_u8.get_kernel_source(), kv_u8.get_kernel_source())
            dst_cpp = torch.empty_like(src_u8_3d)
            tmp_cpp = torch.empty_like(tmp_i32.view(H, W, CH))
            _, ms_cpp_u8 = bench_op(ext.blur_cpp_a_run, ch_p, cv_p, src_u8_3d, tmp_cpp, dst_cpp, warmup=20, iters=iters)
            acc_cpp_u8 = compute_accuracy_info(dst_cpp.cpu().numpy(), expected_u8)
            print(f"   u8 | TL-C++-A (build={build_s:.2f}s): {ms_cpp_u8:.4f}ms ({acc_cpp_u8})")

        src_f32 = torch.randn((H, W, CH) if CH > 1 else (H, W), dtype=torch.float32, device="cuda")
        src_f32_3d = src_f32.view(H, W, CH)
        out_f32_cu = torch.empty_like(src_f32)
        tmp_f32 = torch.empty_like(src_f32)
        expected_f32 = cv2.blur(src_f32.cpu().numpy(), (ksz, ksz))
        if CH == 1:
            expected_f32 = expected_f32[..., None]

        _, ms_cu_f32 = bench_op(cuda_lib.blur_float, src_f32, ksz, out_f32_cu, tmp_f32, warmup=20, iters=iters)
        acc_cu_f32 = compute_accuracy_info(out_f32_cu.view(H, W, CH).cpu().numpy(), expected_f32)

        tmp_tl_f32 = tmp_f32.view(H, W, CH)
        out_f32_tl = torch.empty_like(src_f32_3d)

        def run_tl_f32(x):
            kh_f32(x, tmp_tl_f32)
            kv_f32(tmp_tl_f32, out_f32_tl)
            return out_f32_tl

        _, ms_tl_f32 = bench_op(run_tl_f32, src_f32_3d, warmup=20, iters=iters)
        acc_tl_f32 = compute_accuracy_info(out_f32_tl.cpu().numpy(), expected_f32)
        print(f"  f32 | CUDA: {ms_cu_f32:.4f}ms ({acc_cu_f32}) | TL-Py: {ms_tl_f32:.4f}ms ({acc_tl_f32}) | CUDA/TL={ms_cu_f32/ms_tl_f32:.2f}x")


if __name__ == "__main__":
    main()
