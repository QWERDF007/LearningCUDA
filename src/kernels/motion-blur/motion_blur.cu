#include "common.cuh"

// 稀疏卷积核：仅遍历运动模糊核中非零 (dy, dx, weight) 偏移，避免 >90% 的无效零乘法。
// 使用 2D Block (32x8) 与共享内存缓存稀疏偏移，消除整除与重复全局访存。
template<typename T, typename CT, int CH>
__global__ void motion_blur_sparse_kernel(const T *__restrict__ src, T *__restrict__ dst, const int *__restrict__ dy,
                                          const int *__restrict__ dx, const float *__restrict__ weights, const int nnz,
                                          const int H, const int W)
{
    constexpr int MAX_SMEM_NNZ = 512;
    __shared__ int   s_dy[MAX_SMEM_NNZ];
    __shared__ int   s_dx[MAX_SMEM_NNZ];
    __shared__ float s_w[MAX_SMEM_NNZ];

    const int tid_blk = threadIdx.y * blockDim.x + threadIdx.x;
    const int n_load  = min(nnz, MAX_SMEM_NNZ);
    for (int i = tid_blk; i < n_load; i += blockDim.x * blockDim.y)
    {
        s_dy[i] = dy[i];
        s_dx[i] = dx[i];
        s_w[i]  = weights[i];
    }
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    const int base = (y * W + x) * CH;

    CT sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    if (nnz <= MAX_SMEM_NNZ)
    {
#pragma unroll 4
        for (int i = 0; i < nnz; ++i)
        {
            const int yy = y + s_dy[i];
            const int xx = x + s_dx[i];
            if (static_cast<unsigned>(yy) < static_cast<unsigned>(H) &&
                static_cast<unsigned>(xx) < static_cast<unsigned>(W))
            {
                const float w        = s_w[i];
                const int   src_base = (yy * W + xx) * CH;
#pragma unroll
                for (int c = 0; c < CH; ++c)
                {
                    sums[c] += static_cast<CT>(__ldg(&src[src_base + c])) * w;
                }
            }
        }
    }
    else
    {
        for (int i = 0; i < nnz; ++i)
        {
            const int yy = y + dy[i];
            const int xx = x + dx[i];
            if (static_cast<unsigned>(yy) < static_cast<unsigned>(H) &&
                static_cast<unsigned>(xx) < static_cast<unsigned>(W))
            {
                const float w        = weights[i];
                const int   src_base = (yy * W + xx) * CH;
#pragma unroll
                for (int c = 0; c < CH; ++c)
                {
                    sums[c] += static_cast<CT>(__ldg(&src[src_base + c])) * w;
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        dst[base + c] = saturate_cast<T>(sums[c]);
    }
}

torch::Tensor motion_blur(torch::Tensor src, torch::Tensor dst, const torch::Tensor dy, const torch::Tensor dx,
                          const torch::Tensor weights)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dy, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(dx, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(weights, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(dy)
    CHECK_TORCH_TENSOR_DEVICE(dx)
    CHECK_TORCH_TENSOR_DEVICE(weights)

    const int H   = src.size(0);
    const int W   = src.size(1);
    const int CH  = src.dim() == 2 ? 1 : src.size(2);
    const int nnz = static_cast<int>(weights.numel());
    TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")

    dim3 block(32, 8);
    dim3 grid(divUp(W, 32), divUp(H, 8));

    if (CH == 1)
    {
        motion_blur_sparse_kernel<uint8_t, float, 1>
            <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), dy.data_ptr<int32_t>(),
                              dx.data_ptr<int32_t>(), weights.data_ptr<float>(), nnz, H, W);
    }
    else
    {
        motion_blur_sparse_kernel<uint8_t, float, 3>
            <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), dy.data_ptr<int32_t>(),
                              dx.data_ptr<int32_t>(), weights.data_ptr<float>(), nnz, H, W);
    }
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(motion_blur)
}
