#include "common.cuh"

#define WARP_SIZE 32

template<typename CT>
__device__ __forceinline__ CT warp_reduce_sum(CT val)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

/**
 * @brief float4 向量化 + Warp Shuffle 归约求和核函数（使用双精度累加避免大矩阵精度损失）
 */
template<typename CT>
__global__ void reduce_sum_warp_shuffle_kernel(const float *__restrict__ src, CT *__restrict__ dst, const int N)
{
    __shared__ CT warp_sums[THREADS / WARP_SIZE];

    const unsigned int tid        = threadIdx.x;
    const unsigned int lane       = tid & (WARP_SIZE - 1);
    const unsigned int warp_id    = tid / WARP_SIZE;
    const unsigned int num_warps  = blockDim.x / WARP_SIZE;
    const unsigned int total_vecs = N >> 2;
    const unsigned int grid_vecs  = gridDim.x * blockDim.x;

    CT            local_sum = 0;
    const float4 *src4      = reinterpret_cast<const float4 *>(src);
    for (unsigned int idx = blockIdx.x * blockDim.x + tid; idx < total_vecs; idx += grid_vecs)
    {
        const float4 v = src4[idx];
        local_sum += static_cast<CT>(v.x) + static_cast<CT>(v.y) + static_cast<CT>(v.z) + static_cast<CT>(v.w);
    }

    // 处理尾部不足 4 个元素的部分
    const int tail_start = total_vecs << 2;
    if (blockIdx.x == 0 && tid < (unsigned int)(N - tail_start))
    {
        local_sum += static_cast<CT>(src[tail_start + tid]);
    }

    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0)
    {
        warp_sums[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        CT block_sum = (tid < num_warps) ? warp_sums[tid] : static_cast<CT>(0);
        block_sum    = warp_reduce_sum(block_sum);
        if (tid == 0)
        {
            atomicAdd(dst, block_sum);
        }
    }
}

torch::Tensor reduce_sum(torch::Tensor src)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(src)

    const int     N       = static_cast<int>(src.numel());
    auto          options = torch::TensorOptions().dtype(torch::kFloat64).device(src.device());
    torch::Tensor dst     = torch::zeros({1, 1}, options);

    const int max_blocks = 1024;
    const int grid_size  = min(max_blocks, divUp(divUp(N, 4), THREADS));
    reduce_sum_warp_shuffle_kernel<double>
        <<<max(1, grid_size), THREADS>>>(src.data_ptr<float>(), dst.data_ptr<double>(), N);

    return dst.to(torch::kFloat32);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(reduce_sum)
}
