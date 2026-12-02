#include "host_tvm_ffi.hpp"

// -------------------- TVM-FFI (C++-B) Full 6-Operator Hosts --------------------

void cpp_mat_transpose(const std::string& so_path, torch::Tensor A, torch::Tensor B) {
    auto fn = tl_cpp::get_tvm_fn(so_path);
    fn(tl_cpp::to_tvm_tensor(A), tl_cpp::to_tvm_tensor(B));
}

void cpp_reduce_2stage(
    const std::string& so1,
    const std::string& so2,
    torch::Tensor A,
    torch::Tensor Partials,
    torch::Tensor Out
) {
    auto fn1 = tl_cpp::get_tvm_fn(so1);
    auto fn2 = tl_cpp::get_tvm_fn(so2);
    fn1(tl_cpp::to_tvm_tensor(A), tl_cpp::to_tvm_tensor(Partials));
    fn2(tl_cpp::to_tvm_tensor(Partials), tl_cpp::to_tvm_tensor(Out));
}

void cpp_reduce_atomic(const std::string& so_atom, torch::Tensor A, torch::Tensor Out64) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaMemsetAsync(Out64.data_ptr(), 0, sizeof(double), stream);
    auto fn = tl_cpp::get_tvm_fn(so_atom);
    fn(tl_cpp::to_tvm_tensor(A), tl_cpp::to_tvm_tensor(Out64));
}

void cpp_blur(
    const std::string& so_h,
    const std::string& so_v,
    torch::Tensor Src,
    torch::Tensor Tmp,
    torch::Tensor Dst
) {
    auto fnh = tl_cpp::get_tvm_fn(so_h);
    auto fnv = tl_cpp::get_tvm_fn(so_v);
    fnh(tl_cpp::to_tvm_tensor(Src), tl_cpp::to_tvm_tensor(Tmp));
    fnv(tl_cpp::to_tvm_tensor(Tmp), tl_cpp::to_tvm_tensor(Dst));
}

void cpp_histogram(const std::string& so_hist, torch::Tensor Src, torch::Tensor Out) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaMemsetAsync(Out.data_ptr(), 0, 256 * sizeof(int32_t), stream);
    auto fn = tl_cpp::get_tvm_fn(so_hist);
    fn(tl_cpp::to_tvm_tensor(Src), tl_cpp::to_tvm_tensor(Out));
}

void cpp_gaussian_blur(
    const std::string& so_h,
    const std::string& so_v,
    torch::Tensor Src,
    torch::Tensor Tmp,
    torch::Tensor Dst,
    torch::Tensor Wx,
    torch::Tensor Wy
) {
    auto fnh = tl_cpp::get_tvm_fn(so_h);
    auto fnv = tl_cpp::get_tvm_fn(so_v);
    fnh(tl_cpp::to_tvm_tensor(Src), tl_cpp::to_tvm_tensor(Tmp), tl_cpp::to_tvm_tensor(Wx));
    fnv(tl_cpp::to_tvm_tensor(Tmp), tl_cpp::to_tvm_tensor(Dst), tl_cpp::to_tvm_tensor(Wy));
}

void cpp_find_contours_k1(
    const std::string& so_k1,
    torch::Tensor Src,
    torch::Tensor NbMask,
    torch::Tensor CandKeys,
    torch::Tensor CandCount
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaMemsetAsync(CandCount.data_ptr(), 0, sizeof(int32_t), stream);
    auto fn = tl_cpp::get_tvm_fn(so_k1);
    fn(
        tl_cpp::to_tvm_tensor(Src),
        tl_cpp::to_tvm_tensor(NbMask),
        tl_cpp::to_tvm_tensor(CandKeys),
        tl_cpp::to_tvm_tensor(CandCount)
    );
}

void cpp_find_contours_p2a(
    const std::string& so_p2a,
    torch::Tensor CandKeys,
    torch::Tensor NbMask,
    torch::Tensor NextDir,
    torch::Tensor Dx,
    torch::Tensor Dy,
    torch::Tensor NumCands,
    torch::Tensor CandAlive,
    torch::Tensor CandLenNone,
    torch::Tensor CandLenSimple
) {
    auto fn = tl_cpp::get_tvm_fn(so_p2a);
    fn(
        tl_cpp::to_tvm_tensor(CandKeys),
        tl_cpp::to_tvm_tensor(NbMask),
        tl_cpp::to_tvm_tensor(NextDir),
        tl_cpp::to_tvm_tensor(Dx),
        tl_cpp::to_tvm_tensor(Dy),
        tl_cpp::to_tvm_tensor(NumCands),
        tl_cpp::to_tvm_tensor(CandAlive),
        tl_cpp::to_tvm_tensor(CandLenNone),
        tl_cpp::to_tvm_tensor(CandLenSimple)
    );
}

void cpp_find_contours_jump(
    const std::string& so_jump,
    torch::Tensor A_next_in,
    torch::Tensor B_next_out,
    torch::Tensor C_rank_in,
    torch::Tensor D_rank_out
) {
    auto fn = tl_cpp::get_tvm_fn(so_jump);
    fn(
        tl_cpp::to_tvm_tensor(A_next_in),
        tl_cpp::to_tvm_tensor(B_next_out),
        tl_cpp::to_tvm_tensor(C_rank_in),
        tl_cpp::to_tvm_tensor(D_rank_out)
    );
}

// -------------------- Standalone CUDA Driver .cubin (C++-A) Hosts --------------------

void cubin_mat_transpose(
    const std::string& cubin_path,
    torch::Tensor A,
    torch::Tensor B,
    int gx,
    int gy,
    int threads,
    int smem_bytes
) {
    CUfunction fn = tl_cpp::get_cubin_fn(cubin_path);
    void* pA = A.data_ptr();
    void* pB = B.data_ptr();
    void* args[] = {&pA, &pB};
    CUstream stream = c10::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(
        cuLaunchKernel(fn, gx, gy, 1, threads, 1, 1, smem_bytes, stream, args, nullptr) == CUDA_SUCCESS,
        "cuLaunchKernel mat_transpose failed"
    );
}

void cubin_histogram(
    const std::string& cubin_path,
    torch::Tensor Src,
    torch::Tensor Out,
    int gx,
    int threads,
    int smem_bytes
) {
    CUfunction fn = tl_cpp::get_cubin_fn(cubin_path);
    CUstream stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaMemsetAsync(Out.data_ptr(), 0, 256 * sizeof(int32_t), stream);
    // Alphabetical parameter order emitted by TileLang: (Out, Src, int N)
    void* pOut = Out.data_ptr();
    void* pSrc = Src.data_ptr();
    int N = static_cast<int>(Src.numel());
    void* args[] = {&pOut, &pSrc, &N};
    TORCH_CHECK(
        cuLaunchKernel(fn, gx, 1, 1, threads, 1, 1, smem_bytes, stream, args, nullptr) == CUDA_SUCCESS,
        "cuLaunchKernel histogram failed"
    );
}

void cubin_blur_hv(
    const std::string& cubin_h,
    const std::string& cubin_v,
    torch::Tensor Src,
    torch::Tensor Tmp,
    torch::Tensor Dst,
    int gx_h,
    int gy_h,
    int gx_v,
    int gy_v,
    int threads
) {
    CUfunction fnh = tl_cpp::get_cubin_fn(cubin_h);
    CUfunction fnv = tl_cpp::get_cubin_fn(cubin_v);
    CUstream stream = c10::cuda::getCurrentCUDAStream().stream();
    int H = static_cast<int>(Src.size(0));
    int W = static_cast<int>(Src.size(1));

    // blur_h signature: (Src, Tmp, H, W)
    void* pSrc = Src.data_ptr();
    void* pTmp = Tmp.data_ptr();
    void* args_h[] = {&pSrc, &pTmp, &H, &W};
    TORCH_CHECK(
        cuLaunchKernel(fnh, gx_h, gy_h, 1, threads, 1, 1, 0, stream, args_h, nullptr) == CUDA_SUCCESS,
        "cuLaunchKernel blur_h failed"
    );

    // blur_v signature: (Dst, Tmp, H, W)
    void* pDst = Dst.data_ptr();
    void* args_v[] = {&pDst, &pTmp, &H, &W};
    TORCH_CHECK(
        cuLaunchKernel(fnv, gx_v, gy_v, 1, threads, 1, 1, 0, stream, args_v, nullptr) == CUDA_SUCCESS,
        "cuLaunchKernel blur_v failed"
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cpp_mat_transpose", &cpp_mat_transpose);
    m.def("cpp_reduce_2stage", &cpp_reduce_2stage);
    m.def("cpp_reduce_atomic", &cpp_reduce_atomic);
    m.def("cpp_blur", &cpp_blur);
    m.def("cpp_histogram", &cpp_histogram);
    m.def("cpp_gaussian_blur", &cpp_gaussian_blur);
    m.def("cpp_find_contours_k1", &cpp_find_contours_k1);
    m.def("cpp_find_contours_p2a", &cpp_find_contours_p2a);
    m.def("cpp_find_contours_jump", &cpp_find_contours_jump);
    m.def("cubin_mat_transpose", &cubin_mat_transpose);
    m.def("cubin_histogram", &cubin_histogram);
    m.def("cubin_blur_hv", &cubin_blur_hv);
}
