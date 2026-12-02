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

import torch
import tilelang
import tilelang.language as T
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)


@tilelang.jit
def transpose_tl_kernel(H: int, W: int, dtype: str = "float32", block_M: int = 32, block_N: int = 32):
    @T.prim_func
    def main(
        A: T.Tensor((H, W), dtype),
        B: T.Tensor((W, H), dtype),
    ):
        with T.Kernel(T.ceildiv(W, block_N), T.ceildiv(H, block_M), threads=256) as (bx, by):
            tile = T.alloc_shared((block_M, block_N + 1), dtype)
            T.copy(A[by * block_M, bx * block_N], tile[:block_M, :block_N])
            for j, i in T.Parallel(block_N, block_M):
                gx = bx * block_N + j
                gy = by * block_M + i
                if gx < W and gy < H:
                    B[gx, gy] = tile[i, j]

    return main


def build_cpp_extensions(kernel_u8_src: str, kernel_f32_src: str, so_f32_path: Path, so_u8_path: Path):
    """Compile BOTH C++-A (exported cubin + CUDA Driver cuLaunchKernel PyTorch C++ ext) and C++-B (tvm_ffi C++ loader)."""
    import tvm_ffi

    tl_inc = tilelang.env.TILELANG_TEMPLATE_PATH
    cutlass_inc = tilelang.env.CUTLASS_INCLUDE_DIR
    tvm_ffi_dir = Path(tvm_ffi.__file__).parent
    tvm_ffi_inc = str(tvm_ffi_dir / "include")
    tvm_ffi_lib = str(tvm_ffi_dir / "lib")

    cu_f32 = Path("/tmp/tilelang_cache/tl_trans_f32.cu")
    cu_u8 = Path("/tmp/tilelang_cache/tl_trans_u8.cu")
    cu_f32.write_text(kernel_f32_src)
    cu_u8.write_text(kernel_u8_src)

    t0 = time.perf_counter()
    cubin_f32 = compile_cubin_from_tl_source("tl_trans_f32", cu_f32, [tl_inc, cutlass_inc])
    cubin_u8 = compile_cubin_from_tl_source("tl_trans_u8", cu_u8, [tl_inc, cutlass_inc])

    cpp_a_code = """#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <unordered_map>

static CUfunction load_kernel(const std::string& cubin_path) {
    static std::unordered_map<std::string, CUfunction> cache;
    auto it = cache.find(cubin_path);
    if (it != cache.end()) return it->second;
    CUmodule mod;
    CUfunction fn;
    TORCH_CHECK(cuModuleLoad(&mod, cubin_path.c_str()) == CUDA_SUCCESS, "cuModuleLoad failed");
    TORCH_CHECK(cuModuleGetFunction(&fn, mod, "main_kernel") == CUDA_SUCCESS, "cuModuleGetFunction failed");
    cache.emplace(cubin_path, fn);
    return fn;
}

static inline unsigned divUp(unsigned a, unsigned b) { return (a + b - 1) / b; }

void tl_cpp_a_launch(const std::string& cubin_path, torch::Tensor A, torch::Tensor B, int smem_bytes) {
    CUfunction fn = load_kernel(cubin_path);
    unsigned H = static_cast<unsigned>(A.size(0));
    unsigned W = static_cast<unsigned>(A.size(1));
    void* pA = A.data_ptr();
    void* pB = B.data_ptr();
    void* args[] = {&pA, &pB};
    CUstream stream = c10::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(
        cuLaunchKernel(fn, divUp(W, 32), divUp(H, 32), 1, 256, 1, 1, smem_bytes, stream, args, nullptr) == CUDA_SUCCESS,
        "cuLaunchKernel failed"
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tl_cpp_a_launch", &tl_cpp_a_launch);
}
"""
    cpp_a_path = Path("/tmp/tilelang_cache/transpose_tl_cpp_a.cpp")
    cpp_a_path.write_text(cpp_a_code)
    ext_a = compile_cpp_torch_ext(
        "transpose_tl_cpp_a_ext",
        cpp_a_path,
        extra_ldflags=["-L/usr/local/cuda-12.0/lib64/stubs", "-lcuda"],
    )
    t_cpp_a_build = time.perf_counter() - t0

    # C++-B: Load TileLang exported .so via TVM FFI Module::LoadFromFile inside C++ PyTorch extension
    cpp_b_code = """#include <tvm/ffi/tvm_ffi.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/container/tensor.h>
#include <torch/extension.h>
#include <ATen/DLConvertor.h>
#include <unordered_map>

static tvm::ffi::Function get_fn(const std::string& so_path) {
    static std::unordered_map<std::string, tvm::ffi::Module> mods;
    auto it = mods.find(so_path);
    if (it == mods.end()) {
        it = mods.emplace(so_path, tvm::ffi::Module::LoadFromFile(so_path)).first;
    }
    return it->second->GetFunction("main").value();
}

void tl_cpp_b_run(const std::string& so_path, torch::Tensor A, torch::Tensor B) {
    auto fn = get_fn(so_path);
    DLManagedTensor* dl_a = at::toDLPack(A);
    DLManagedTensor* dl_b = at::toDLPack(B);
    auto t_a = tvm::ffi::Tensor::FromDLPack(dl_a);
    auto t_b = tvm::ffi::Tensor::FromDLPack(dl_b);
    fn(t_a, t_b);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tl_cpp_b_run", &tl_cpp_b_run);
}
"""
    gen_cpp_b = Path("/tmp/tilelang_cache/transpose_tl_cpp_b.cpp")
    gen_cpp_b.write_text(cpp_b_code)
    ext_b = None
    cpp_b_err = None
    try:
        ext_b = compile_cpp_torch_ext(
            "transpose_tl_cpp_b_ext",
            gen_cpp_b,
            extra_includes=[tvm_ffi_inc],
            extra_ldflags=[f"-L{tvm_ffi_lib}", "-ltvm_ffi", f"-Wl,-rpath,{tvm_ffi_lib}"],
        )
    except Exception as exc:
        cpp_b_err = str(exc)

    return ext_a, str(cubin_f32), str(cubin_u8), t_cpp_a_build, ext_b, cpp_b_err


def main():
    t0 = time.perf_counter()
    cuda_lib = load_cuda_baseline("mat-transpose", "mat_transpose.cu", "mat_transpose_cuda_base")
    cuda_build_s = time.perf_counter() - t0
    print(f"[INFO] Native CUDA build time: {cuda_build_s:.3f}s | Core LoC: {count_code_lines(Path(__file__).resolve().parents[2] / 'cuda' / 'mat-transpose' / 'mat_transpose.cu')}")

    # Test BOTH (4096, 46000) and (4091, 4093)
    for H, W in [(4096, 46000), (4091, 4093)]:
        print("-" * 95)
        print(f"mat-transpose Pilot: H={H}, W={W}")

        t0 = time.perf_counter()
        tl_f32 = transpose_tl_kernel(H, W, "float32", 32, 32)
        tl_f32_jit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        tl_u8 = transpose_tl_kernel(H, W, "uint8", 32, 32)
        tl_u8_jit_s = time.perf_counter() - t0

        if H == 4096 and W == 46000:
            print(f"[JIT] TileLang compile f32={tl_f32_jit_s:.3f}s, u8={tl_u8_jit_s:.3f}s")
            print("[Generated CUDA kernel snippet (f32)]:")
            print(tl_f32.get_kernel_source()[:900])

            so_f32 = Path("/tmp/tilelang_cache/transpose_f32_4096_46000.so")
            so_u8 = Path("/tmp/tilelang_cache/transpose_u8_4096_46000.so")
            tl_f32.export_library(str(so_f32))
            tl_u8.export_library(str(so_u8))
            ext_a, cubin_f32, cubin_u8, cpp_a_s, ext_b, cpp_b_err = build_cpp_extensions(
                tl_u8.get_kernel_source(), tl_f32.get_kernel_source(), so_f32, so_u8
            )
            print(f"[C++-A] Exported cubin + PyTorch C++ Driver ext compiled in {cpp_a_s:.3f}s")
            if ext_b is not None:
                print("[C++-B] tvm_ffi Module::LoadFromFile C++ extension compiled OK!")
            else:
                print(f"[C++-B] tvm_ffi C++ build note: {cpp_b_err[:400]}")

        iters = 200 if H * W > 100_000_000 else 500
        a_f32 = torch.randn((H, W), dtype=torch.float32, device="cuda")
        out_f32 = torch.empty((W, H), dtype=torch.float32, device="cuda")
        expected_f32 = a_f32.T.cpu().numpy()

        _, ms_cuda_f32 = bench_op(cuda_lib.mat_transpose_float, a_f32, out_f32, warmup=20, iters=iters)
        acc_cuda_f32 = compute_accuracy_info(out_f32.cpu().numpy(), expected_f32)

        tl_out_f32 = torch.empty((W, H), dtype=torch.float32, device="cuda")
        _, ms_tl_f32 = bench_op(tl_f32, a_f32, tl_out_f32, warmup=20, iters=iters)
        acc_tl_f32 = compute_accuracy_info(tl_out_f32.cpu().numpy(), expected_f32)

        print(f"  f32 | CUDA: {ms_cuda_f32:.4f}ms ({acc_cuda_f32}) | TL-Py: {ms_tl_f32:.4f}ms ({acc_tl_f32}) | Ratio CUDA/TL={ms_cuda_f32/ms_tl_f32:.2f}x")

        if H == 4096 and W == 46000:
            out_cpp_a = torch.empty((W, H), dtype=torch.float32, device="cuda")
            _, ms_cpp_a = bench_op(ext_a.tl_cpp_a_launch, cubin_f32, a_f32, out_cpp_a, 32 * 33 * 4, warmup=20, iters=iters)
            acc_cpp_a = compute_accuracy_info(out_cpp_a.cpu().numpy(), expected_f32)
            print(f"  f32 | TL-C++-A (cubin + CU): {ms_cpp_a:.4f}ms ({acc_cpp_a})")
            if ext_b is not None:
                out_cpp_b = torch.empty((W, H), dtype=torch.float32, device="cuda")
                _, ms_cpp_b = bench_op(ext_b.tl_cpp_b_run, str(so_f32), a_f32, out_cpp_b, warmup=20, iters=iters)
                acc_cpp_b = compute_accuracy_info(out_cpp_b.cpu().numpy(), expected_f32)
                print(f"  f32 | TL-C++-B (tvm_ffi .so): {ms_cpp_b:.4f}ms ({acc_cpp_b})")

        a_u8 = torch.randint(0, 256, (H, W), dtype=torch.uint8, device="cuda")
        out_u8 = torch.empty((W, H), dtype=torch.uint8, device="cuda")
        expected_u8 = a_u8.T.cpu().numpy()

        _, ms_cuda_u8 = bench_op(cuda_lib.mat_transpose_uint8_t, a_u8, out_u8, warmup=20, iters=iters)
        acc_cuda_u8 = compute_accuracy_info(out_u8.cpu().numpy(), expected_u8)

        tl_out_u8 = torch.empty((W, H), dtype=torch.uint8, device="cuda")
        _, ms_tl_u8 = bench_op(tl_u8, a_u8, tl_out_u8, warmup=20, iters=iters)
        acc_tl_u8 = compute_accuracy_info(tl_out_u8.cpu().numpy(), expected_u8)

        print(f"   u8 | CUDA: {ms_cuda_u8:.4f}ms ({acc_cuda_u8}) | TL-Py: {ms_tl_u8:.4f}ms ({acc_tl_u8}) | Ratio CUDA/TL={ms_cuda_u8/ms_tl_u8:.2f}x")
        if H == 4096 and W == 46000:
            out_cpp_a_u8 = torch.empty((W, H), dtype=torch.uint8, device="cuda")
            _, ms_cpp_a_u8 = bench_op(ext_a.tl_cpp_a_launch, cubin_u8, a_u8, out_cpp_a_u8, 32 * 33 * 1, warmup=20, iters=iters)
            acc_cpp_a_u8 = compute_accuracy_info(out_cpp_a_u8.cpu().numpy(), expected_u8)
            print(f"   u8 | TL-C++-A (cubin + CU): {ms_cpp_a_u8:.4f}ms ({acc_cpp_a_u8})")


if __name__ == "__main__":
    main()
