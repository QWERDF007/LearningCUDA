#include "common.cuh"

#define WARP_SIZE 32

template<int BLOCK_SIZE>
__global__ void histogram_u8x4_warp_kernel(const uint8_t *__restrict__ in, uint32_t *__restrict__ out, const int N)
{
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
    __shared__ uint32_t s_hist[WARPS_PER_BLOCK * 256];

    for (int i = threadIdx.x; i < WARPS_PER_BLOCK * 256; i += BLOCK_SIZE)
    {
        s_hist[i] = 0;
    }
    __syncthreads();

    const int warpId    = threadIdx.x >> 5;
    uint32_t *warp_hist = s_hist + warpId * 256;

    const int global_thread = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    const int total_threads = gridDim.x * BLOCK_SIZE;

    const int N4 = (N >> 2);
    for (int idx4 = global_thread; idx4 < N4; idx4 += total_threads)
    {
        const uchar4 v = reinterpret_cast<const uchar4 *>(in)[idx4];
        atomicAdd(&warp_hist[v.x], 1u);
        atomicAdd(&warp_hist[v.y], 1u);
        atomicAdd(&warp_hist[v.z], 1u);
        atomicAdd(&warp_hist[v.w], 1u);
    }

    const int tail_start = N4 << 2;
    for (int i = tail_start + global_thread; i < N; i += total_threads)
    {
        atomicAdd(&warp_hist[in[i]], 1u);
    }
    __syncthreads();

    for (int bin = threadIdx.x; bin < 256; bin += BLOCK_SIZE)
    {
        uint32_t sum = 0;
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w)
        {
            sum += s_hist[w * 256 + bin];
        }
        if (sum)
            atomicAdd(&out[bin], sum);
    }
}

__global__ void equalize_lut_opt_kernel(const uint32_t *__restrict__ hist, uint8_t *__restrict__ lut, const int total)
{
    __shared__ uint32_t s_cdf[256];
    const int           tid = threadIdx.x;

    s_cdf[tid] = hist[tid];
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1)
    {
        const int i = (tid + 1) * offset * 2 - 1;
        if (i < 256)
            s_cdf[i] += s_cdf[i - offset];
        __syncthreads();
    }

    if (tid == 0)
        s_cdf[255] = 0;
    __syncthreads();

    for (int offset = 128; offset >= 1; offset >>= 1)
    {
        const int i = (tid + 1) * offset * 2 - 1;
        if (i < 256)
        {
            const uint32_t t  = s_cdf[i - offset];
            s_cdf[i - offset] = s_cdf[i];
            s_cdf[i] += t;
        }
        __syncthreads();
    }

    __shared__ uint32_t cdf_min;
    __shared__ float    scale;
    if (tid == 0)
    {
        int i = 0;
        while (i < 256 && hist[i] == 0) ++i;
        cdf_min = (i < 256 ? s_cdf[i] + hist[i] : 0);
        scale   = 255.0f / static_cast<float>(total - cdf_min);
    }
    __syncthreads();

    if (cdf_min == static_cast<uint32_t>(total))
    {
        lut[tid] = static_cast<uint8_t>(tid);
    }
    else if (total > 0)
    {
        const uint32_t sum = s_cdf[tid] + hist[tid];
        lut[tid]           = saturate_cast<uint8_t>((sum - cdf_min) * scale);
    }
    else
    {
        lut[tid] = 0;
    }
}

__global__ void apply_lut_u8x16_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                       const uint8_t *__restrict__ lut, const int N)
{
    __shared__ uint8_t s_lut[256];
    if (threadIdx.x < 256)
    {
        s_lut[threadIdx.x] = lut[threadIdx.x];
    }
    __syncthreads();

    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 16;
    if (idx >= N)
        return;

    if (idx + 16 <= N)
    {
        uint8_t in_pack[16], out_pack[16];
        *reinterpret_cast<uint4 *>(in_pack) = reinterpret_cast<const uint4 *>(src)[vec_idx];
#pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            out_pack[i] = s_lut[in_pack[i]];
        }
        reinterpret_cast<uint4 *>(dst)[vec_idx] = *reinterpret_cast<uint4 *>(out_pack);
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            dst[i] = s_lut[src[i]];
        }
    }
}

void equalize_hist(torch::Tensor src, torch::Tensor dst)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src, dst)

    auto hist_options = torch::TensorOptions().dtype(torch::kUInt32).device(src.device());
    auto lut_options  = torch::TensorOptions().dtype(torch::kUInt8).device(src.device());

    torch::Tensor hist = torch::zeros({256}, hist_options);
    torch::Tensor lut  = torch::zeros({256}, lut_options);

    const int N        = static_cast<int>(src.numel());
    const int min_grid = divUp(N, THREADS * 4);
    const int max_grid = 128 * 4;
    const int grid_h   = max(1, min(min_grid, max_grid));

    histogram_u8x4_warp_kernel<THREADS><<<grid_h, THREADS>>>(src.data_ptr<uint8_t>(), hist.data_ptr<uint32_t>(), N);
    equalize_lut_opt_kernel<<<1, 256>>>(hist.data_ptr<uint32_t>(), lut.data_ptr<uint8_t>(), N);

    dim3 grid_lut(divUp(N, THREADS * 16));
    apply_lut_u8x16_kernel<<<grid_lut, THREADS>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(),
                                                  lut.data_ptr<uint8_t>(), N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(equalize_hist)
}
