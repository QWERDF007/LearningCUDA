#include "common.cuh"

/**
 * @brief 128-bit 向量化亮度/对比度调整核函数（匹配 cv2.convertScaleAbs）
 */
__global__ void change_brightness_u8x16_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                               const double alpha, const double beta, const int total_bytes)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 16;
    if (idx >= total_bytes)
        return;

    if (idx + 16 <= total_bytes)
    {
        uint8_t in_pack[16], out_pack[16];
        *reinterpret_cast<uint4 *>(in_pack) = reinterpret_cast<const uint4 *>(src)[vec_idx];
#pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            out_pack[i] = saturate_cast<uint8_t>(fabs(in_pack[i] * alpha + beta));
        }
        reinterpret_cast<uint4 *>(dst)[vec_idx] = *reinterpret_cast<uint4 *>(out_pack);
    }
    else
    {
        for (int i = idx; i < total_bytes; ++i)
        {
            dst[i] = saturate_cast<uint8_t>(fabs(src[i] * alpha + beta));
        }
    }
}

void change_brightness_uint8_t(torch::Tensor src, torch::Tensor dst, const double alpha, const double beta)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src, dst)

    const int total_bytes = static_cast<int>(src.numel());
    dim3      block(THREADS);
    dim3      grid(divUp(total_bytes, THREADS * 16));
    change_brightness_u8x16_kernel<<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), alpha, beta,
                                                    total_bytes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(change_brightness_uint8_t)
}
