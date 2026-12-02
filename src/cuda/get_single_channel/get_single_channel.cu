#include "common.cuh"

/**
 * @brief 每线程处理 4 个像素，合并写入 uchar4 单通道结果
 */
__global__ void get_channel_u8x4_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const int cidx,
                                        const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const int base = idx * 3 + cidx;
        uchar4    out4;
        out4.x                                   = src[base];
        out4.y                                   = src[base + 3];
        out4.z                                   = src[base + 6];
        out4.w                                   = src[base + 9];
        reinterpret_cast<uchar4 *>(dst)[vec_idx] = out4;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            dst[i] = src[i * 3 + cidx];
        }
    }
}

/**
 * @brief 每线程处理 4 个像素，合并写入 uchar4 双通道饱和差值结果
 */
__global__ void channel_subtract_u8x4_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const int ci,
                                             const int cj, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const int base = idx * 3;
        uchar4    out4;
        out4.x = saturate_cast<uint8_t>(static_cast<int>(src[base + ci]) - static_cast<int>(src[base + cj]));
        out4.y = saturate_cast<uint8_t>(static_cast<int>(src[base + 3 + ci]) - static_cast<int>(src[base + 3 + cj]));
        out4.z = saturate_cast<uint8_t>(static_cast<int>(src[base + 6 + ci]) - static_cast<int>(src[base + 6 + cj]));
        out4.w = saturate_cast<uint8_t>(static_cast<int>(src[base + 9 + ci]) - static_cast<int>(src[base + 9 + cj]));
        reinterpret_cast<uchar4 *>(dst)[vec_idx] = out4;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            const int base = i * 3;
            dst[i]         = saturate_cast<uint8_t>(static_cast<int>(src[base + ci]) - static_cast<int>(src[base + cj]));
        }
    }
}

void get_single_channel_uint8_t(torch::Tensor src, torch::Tensor dst, const int c1, const int c2)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)

    const int N = src.size(0) * src.size(1);
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS * 4));
    get_channel_u8x4_kernel<<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), c1, N);
}

void channel_subtract_uint8_t(torch::Tensor src, torch::Tensor dst, const int c1, const int c2)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)

    const int N = src.size(0) * src.size(1);
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS * 4));
    channel_subtract_u8x4_kernel<<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), c1, c2, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(get_single_channel_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(channel_subtract_uint8_t)
}
