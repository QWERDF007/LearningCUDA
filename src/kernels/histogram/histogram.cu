#include "common.cuh"

#define WARP_SIZE 32

template<int BLOCK_SIZE>
__global__ void histogram_u8x4_warp_kernel(const uint8_t *__restrict__ in, int32_t *__restrict__ out, const int N)
{
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    __shared__ int s_hist[WARPS_PER_BLOCK * 256];

    for (int i = threadIdx.x; i < WARPS_PER_BLOCK * 256; i += BLOCK_SIZE)
    {
        s_hist[i] = 0;
    }
    __syncthreads();

    const int warpId    = threadIdx.x >> 5;
    int      *warp_hist = s_hist + warpId * 256;

    const int global_thread = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int total_threads = gridDim.x * BLOCK_SIZE;

    const int N4 = (N >> 2);
    for (int idx4 = global_thread; idx4 < N4; idx4 += total_threads)
    {
        const uchar4 v = reinterpret_cast<const uchar4 *>(in)[idx4];
        atomicAdd(&warp_hist[v.x], 1);
        atomicAdd(&warp_hist[v.y], 1);
        atomicAdd(&warp_hist[v.z], 1);
        atomicAdd(&warp_hist[v.w], 1);
    }

    const int tail_start = N4 << 2;
    for (int i = tail_start + global_thread; i < N; i += total_threads)
    {
        atomicAdd(&warp_hist[in[i]], 1);
    }
    __syncthreads();

    for (int bin = threadIdx.x; bin < 256; bin += BLOCK_SIZE)
    {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w)
        {
            sum += s_hist[w * 256 + bin];
        }
        if (sum)
            atomicAdd(&out[bin], sum);
    }
}

__global__ void histogram_i32x4_kernel(const int32_t *__restrict__ in, int32_t *__restrict__ out, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const int4 in4 = reinterpret_cast<const int4 *>(in)[vec_idx];
        atomicAdd(&out[in4.x], 1);
        atomicAdd(&out[in4.y], 1);
        atomicAdd(&out[in4.z], 1);
        atomicAdd(&out[in4.w], 1);
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            atomicAdd(&out[in[i]], 1);
        }
    }
}

torch::Tensor histogram_u8x4_warp(torch::Tensor in)
{
    CHECK_TORCH_TENSOR_DTYPE(in, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(in)

    auto          options = torch::TensorOptions().dtype(torch::kInt32).device(in.device());
    torch::Tensor out     = torch::zeros({256}, options);

    const int N        = static_cast<int>(in.numel());
    const int block    = THREADS;
    const int min_grid = divUp(N, block * 4);
    const int max_grid = 128 * 4;
    const int grid     = max(1, min(min_grid, max_grid));

    histogram_u8x4_warp_kernel<THREADS><<<grid, block>>>(in.data_ptr<uint8_t>(), out.data_ptr<int32_t>(), N);
    return out;
}

torch::Tensor histogram_i32x4(torch::Tensor in)
{
    CHECK_TORCH_TENSOR_DTYPE(in, torch::kInt32)
    CHECK_TORCH_TENSOR_DEVICE(in)

    const int     M       = torch::max(in).item().to<int>();
    auto          options = torch::TensorOptions().dtype(torch::kInt32).device(in.device());
    torch::Tensor out     = torch::zeros({M + 1}, options);

    const int N = static_cast<int>(in.numel());
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS * 4));
    histogram_i32x4_kernel<<<grid, block>>>(in.data_ptr<int32_t>(), out.data_ptr<int32_t>(), N);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(histogram_u8x4_warp)
    TORCH_BINDING_COMMON_EXTENSION(histogram_i32x4)
}
