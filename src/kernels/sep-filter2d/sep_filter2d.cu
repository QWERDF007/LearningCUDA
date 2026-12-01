#include "common.cuh"

template<typename T, typename CT, typename KT, int CH>
__global__ void filter_h_kernel(const T *__restrict__ src, CT *__restrict__ dst, const KT *__restrict__ kernel,
                                const int ksize, const int H, const int W, const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;

    const int y      = tid / W;
    const int x      = tid % W;
    const int anchor = ksize / 2;
    const int base   = tid * CH;
    const int row    = y * W;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sum = 0;
        for (int k = 0; k < ksize; ++k)
        {
            const int xx = border_reflect_101_no_branch(x + k - anchor, W);
            sum += static_cast<CT>(src[(row + xx) * CH + c]) * static_cast<CT>(kernel[k]);
        }
        dst[base + c] = sum;
    }
}

template<typename CT, typename DT, typename KT, int CH>
__global__ void filter_v_kernel(const CT *__restrict__ src, DT *__restrict__ dst, const KT *__restrict__ kernel,
                                const int ksize, const int H, const int W, const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;

    const int y      = tid / W;
    const int x      = tid % W;
    const int anchor = ksize / 2;
    const int base   = tid * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sum = 0;
        for (int k = 0; k < ksize; ++k)
        {
            const int yy = border_reflect_101_no_branch(y + k - anchor, H);
            sum += src[(yy * W + x) * CH + c] * static_cast<CT>(kernel[k]);
        }
        dst[base + c] = saturate_cast<DT>(sum);
    }
}

// 融合水平两路：单次读取输入图像，同时计算 d2x 的水平部分 (kx) 和 d2y 的水平部分 (ky)
template<typename T, typename CT, typename KT, int CH>
__global__ void laplacian_h_fused_kernel(const T *__restrict__ src, CT *__restrict__ tmp_x, CT *__restrict__ tmp_y,
                                         const KT *__restrict__ kx, const KT *__restrict__ ky, const int ksize,
                                         const int H, const int W, const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;

    const int y      = tid / W;
    const int x      = tid % W;
    const int anchor = ksize / 2;
    const int base   = tid * CH;
    const int row    = y * W;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sx = 0;
        CT sy = 0;
        for (int k = 0; k < ksize; ++k)
        {
            const int xx = border_reflect_101_no_branch(x + k - anchor, W);
            const CT  v  = static_cast<CT>(src[(row + xx) * CH + c]);
            sx += v * static_cast<CT>(kx[k]);
            sy += v * static_cast<CT>(ky[k]);
        }
        tmp_x[base + c] = sx;
        tmp_y[base + c] = sy;
    }
}

// 融合垂直两路与累加写回：使用 int32_t 完整累加 d2x + d2y，最后再 saturate_cast 到 int16_t，彻底消除 K=7 过早饱和误差
template<typename CT, typename DT, typename KT, int CH>
__global__ void laplacian_v_fused_kernel(const CT *__restrict__ tmp_x, const CT *__restrict__ tmp_y,
                                         DT *__restrict__ dst, const KT *__restrict__ kx, const KT *__restrict__ ky,
                                         const int ksize, const int H, const int W, const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;

    const int y      = tid / W;
    const int x      = tid % W;
    const int anchor = ksize / 2;
    const int base   = tid * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        CT sum = 0;
        for (int k = 0; k < ksize; ++k)
        {
            const int yy  = border_reflect_101_no_branch(y + k - anchor, H);
            const int idx = (yy * W + x) * CH + c;
            // d2x = (src * kx) * ky, d2y = (src * ky) * kx
            sum += tmp_x[idx] * static_cast<CT>(ky[k]) + tmp_y[idx] * static_cast<CT>(kx[k]);
        }
        dst[base + c] = saturate_cast<DT>(sum);
    }
}

torch::Tensor sep_filter2D(torch::Tensor src, torch::Tensor tmp, const torch::Tensor kx, const torch::Tensor ky,
                           torch::Tensor dst, const int ksh, const int ksw)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kInt16)
    CHECK_TORCH_TENSOR_DTYPE(kx, torch::kInt8)
    CHECK_TORCH_TENSOR_DTYPE(ky, torch::kInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(kx)
    CHECK_TORCH_TENSOR_DEVICE(ky)

    const int H  = src.size(0);
    const int W  = src.size(1);
    const int CH = src.dim() == 2 ? 1 : src.size(2);
    const int N  = H * W;
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS));

    if (CH == 1)
    {
        filter_h_kernel<uint8_t, int32_t, int8_t, 1>
            <<<grid, block>>>(src.data_ptr<uint8_t>(), tmp.data_ptr<int32_t>(), kx.data_ptr<int8_t>(), ksw, H, W, N);
        filter_v_kernel<int32_t, int16_t, int8_t, 1>
            <<<grid, block>>>(tmp.data_ptr<int32_t>(), dst.data_ptr<int16_t>(), ky.data_ptr<int8_t>(), ksh, H, W, N);
    }
    else if (CH == 3)
    {
        filter_h_kernel<uint8_t, int32_t, int8_t, 3>
            <<<grid, block>>>(src.data_ptr<uint8_t>(), tmp.data_ptr<int32_t>(), kx.data_ptr<int8_t>(), ksw, H, W, N);
        filter_v_kernel<int32_t, int16_t, int8_t, 3>
            <<<grid, block>>>(tmp.data_ptr<int32_t>(), dst.data_ptr<int16_t>(), ky.data_ptr<int8_t>(), ksh, H, W, N);
    }
    return dst;
}

torch::Tensor laplacian(torch::Tensor src, torch::Tensor tmp0, torch::Tensor tmp1, const torch::Tensor kx,
                        const torch::Tensor ky, torch::Tensor dst, const int ksh, const int ksw)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp0, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(tmp1, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kInt16)
    CHECK_TORCH_TENSOR_DTYPE(kx, torch::kInt8)
    CHECK_TORCH_TENSOR_DTYPE(ky, torch::kInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp0)
    CHECK_TORCH_TENSOR_DEVICE(tmp1)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(kx)
    CHECK_TORCH_TENSOR_DEVICE(ky)

    const int H  = src.size(0);
    const int W  = src.size(1);
    const int CH = src.dim() == 2 ? 1 : src.size(2);
    const int N  = H * W;
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS));

    if (CH == 1)
    {
        laplacian_h_fused_kernel<uint8_t, int32_t, int8_t, 1>
            <<<grid, block>>>(src.data_ptr<uint8_t>(), tmp0.data_ptr<int32_t>(), tmp1.data_ptr<int32_t>(),
                              kx.data_ptr<int8_t>(), ky.data_ptr<int8_t>(), ksw, H, W, N);
        laplacian_v_fused_kernel<int32_t, int16_t, int8_t, 1>
            <<<grid, block>>>(tmp0.data_ptr<int32_t>(), tmp1.data_ptr<int32_t>(), dst.data_ptr<int16_t>(),
                              kx.data_ptr<int8_t>(), ky.data_ptr<int8_t>(), ksh, H, W, N);
    }
    else if (CH == 3)
    {
        laplacian_h_fused_kernel<uint8_t, int32_t, int8_t, 3>
            <<<grid, block>>>(src.data_ptr<uint8_t>(), tmp0.data_ptr<int32_t>(), tmp1.data_ptr<int32_t>(),
                              kx.data_ptr<int8_t>(), ky.data_ptr<int8_t>(), ksw, H, W, N);
        laplacian_v_fused_kernel<int32_t, int16_t, int8_t, 3>
            <<<grid, block>>>(tmp0.data_ptr<int32_t>(), tmp1.data_ptr<int32_t>(), dst.data_ptr<int16_t>(),
                              kx.data_ptr<int8_t>(), ky.data_ptr<int8_t>(), ksh, H, W, N);
    }
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(sep_filter2D)
    TORCH_BINDING_COMMON_EXTENSION(laplacian)
}
