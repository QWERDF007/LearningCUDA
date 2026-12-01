#include "common.cuh"

enum class ThreshMode
{
    BINARY     = 0, // cv2.THRESH_BINARY
    BINARY_INV = 1, // cv2.THRESH_BINARY_INV
    TRUNC      = 2, // cv2.THRESH_TRUNC
    TOZERO     = 3, // cv2.THRESH_TOZERO
    TOZERO_INV = 4  // cv2.THRESH_TOZERO_INV
};

template<typename T, ThreshMode Mode>
__device__ __forceinline__ T apply_threshold(const T val, const T thresh, const T maxval)
{
    if constexpr (Mode == ThreshMode::BINARY)
        return val > thresh ? maxval : static_cast<T>(0);
    else if constexpr (Mode == ThreshMode::BINARY_INV)
        return val > thresh ? static_cast<T>(0) : maxval;
    else if constexpr (Mode == ThreshMode::TRUNC)
        return val > thresh ? thresh : val;
    else if constexpr (Mode == ThreshMode::TOZERO)
        return val > thresh ? val : static_cast<T>(0);
    else
        return val > thresh ? static_cast<T>(0) : val;
}

template<ThreshMode Mode>
__global__ void threshold_u8x16_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const uint8_t thresh,
                                       const uint8_t maxval, const int total_bytes)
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
            out_pack[i] = apply_threshold<uint8_t, Mode>(in_pack[i], thresh, maxval);
        }
        reinterpret_cast<uint4 *>(dst)[vec_idx] = *reinterpret_cast<uint4 *>(out_pack);
    }
    else
    {
        for (int i = idx; i < total_bytes; ++i)
        {
            dst[i] = apply_threshold<uint8_t, Mode>(src[i], thresh, maxval);
        }
    }
}

template<ThreshMode Mode>
__global__ void threshold_f32x4_kernel(const float *__restrict__ src, float *__restrict__ dst, const float thresh,
                                       const float maxval, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const float4 in4 = reinterpret_cast<const float4 *>(src)[vec_idx];
        float4       out4;
        out4.x                                   = apply_threshold<float, Mode>(in4.x, thresh, maxval);
        out4.y                                   = apply_threshold<float, Mode>(in4.y, thresh, maxval);
        out4.z                                   = apply_threshold<float, Mode>(in4.z, thresh, maxval);
        out4.w                                   = apply_threshold<float, Mode>(in4.w, thresh, maxval);
        reinterpret_cast<float4 *>(dst)[vec_idx] = out4;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            dst[i] = apply_threshold<float, Mode>(src[i], thresh, maxval);
        }
    }
}

template<ThreshMode Mode>
void launch_threshold_u8(const uint8_t *src, uint8_t *dst, uint8_t thresh, uint8_t maxval, int total_bytes)
{
    dim3 block(THREADS);
    dim3 grid(divUp(total_bytes, THREADS * 16));
    threshold_u8x16_kernel<Mode><<<grid, block>>>(src, dst, thresh, maxval, total_bytes);
}

template<ThreshMode Mode>
void launch_threshold_f32(const float *src, float *dst, float thresh, float maxval, int N)
{
    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS * 4));
    threshold_f32x4_kernel<Mode><<<grid, block>>>(src, dst, thresh, maxval, N);
}

void threshold_uint8_t(torch::Tensor src, torch::Tensor dst, const uint8_t thresh, const uint8_t maxval, const int op)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src, dst)

    const int      total_bytes = static_cast<int>(src.numel());
    const uint8_t *s           = src.data_ptr<uint8_t>();
    uint8_t       *d           = dst.data_ptr<uint8_t>();

    switch (op)
    {
    case 0: launch_threshold_u8<ThreshMode::BINARY>(s, d, thresh, maxval, total_bytes); break;
    case 1: launch_threshold_u8<ThreshMode::BINARY_INV>(s, d, thresh, maxval, total_bytes); break;
    case 2: launch_threshold_u8<ThreshMode::TRUNC>(s, d, thresh, maxval, total_bytes); break;
    case 3: launch_threshold_u8<ThreshMode::TOZERO>(s, d, thresh, maxval, total_bytes); break;
    case 4: launch_threshold_u8<ThreshMode::TOZERO_INV>(s, d, thresh, maxval, total_bytes); break;
    default: TORCH_CHECK(false, "Unsupported threshold op: ", op);
    }
}

void threshold_float(torch::Tensor src, torch::Tensor dst, const float thresh, const float maxval, const int op)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src, dst)

    const int    N = static_cast<int>(src.numel());
    const float *s = src.data_ptr<float>();
    float       *d = dst.data_ptr<float>();

    switch (op)
    {
    case 0: launch_threshold_f32<ThreshMode::BINARY>(s, d, thresh, maxval, N); break;
    case 1: launch_threshold_f32<ThreshMode::BINARY_INV>(s, d, thresh, maxval, N); break;
    case 2: launch_threshold_f32<ThreshMode::TRUNC>(s, d, thresh, maxval, N); break;
    case 3: launch_threshold_f32<ThreshMode::TOZERO>(s, d, thresh, maxval, N); break;
    case 4: launch_threshold_f32<ThreshMode::TOZERO_INV>(s, d, thresh, maxval, N); break;
    default: TORCH_CHECK(false, "Unsupported threshold op: ", op);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(threshold_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(threshold_float)
}
