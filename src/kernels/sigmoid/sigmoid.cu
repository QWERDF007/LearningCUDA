#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float _sigmoid_f32(float v)
{
    v = fminf(fmaxf(v, MIN_EXP_F32), MAX_EXP_F32);
    return 1.0f / (1.0f + expf(-v));
}

__device__ __forceinline__ half _sigmoid_f16(half v)
{
    v              = __hmin(__hmax(v, MIN_EXP_F16), MAX_EXP_F16);
    const half one = __float2half(1.0f);
    return one / (one + hexp(-v));
}

/**
 * @brief 128-bit 向量化 float32 Sigmoid 核函数（支持任意长度）
 */
__global__ void sigmoid_f32x4_kernel(const float *__restrict__ x, float *__restrict__ y, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const float4 reg_x = reinterpret_cast<const float4 *>(x)[vec_idx];
        float4       reg_y;
        reg_y.x                                = _sigmoid_f32(reg_x.x);
        reg_y.y                                = _sigmoid_f32(reg_x.y);
        reg_y.z                                = _sigmoid_f32(reg_x.z);
        reg_y.w                                = _sigmoid_f32(reg_x.w);
        reinterpret_cast<float4 *>(y)[vec_idx] = reg_y;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            y[i] = _sigmoid_f32(x[i]);
        }
    }
}

/**
 * @brief half2 向量化 float16 Sigmoid 核函数（支持任意长度）
 */
__global__ void sigmoid_f16x2_kernel(const half *__restrict__ x, half *__restrict__ y, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 2;
    if (idx >= N)
        return;

    if (idx + 2 <= N)
    {
        const half2 reg_x = reinterpret_cast<const half2 *>(x)[vec_idx];
        half2       reg_y;
        reg_y.x                               = _sigmoid_f16(reg_x.x);
        reg_y.y                               = _sigmoid_f16(reg_x.y);
        reinterpret_cast<half2 *>(y)[vec_idx] = reg_y;
    }
    else
    {
        y[idx] = _sigmoid_f16(x[idx]);
    }
}

#define TORCH_BINDING_SIGMOID(packed_type, torch_type, element_type, n_elements)                              \
    void sigmoid_##packed_type(torch::Tensor in, torch::Tensor out)                                           \
    {                                                                                                         \
        CHECK_TORCH_TENSOR_DTYPE(in, torch_type)                                                              \
        CHECK_TORCH_TENSOR_DTYPE(out, torch_type)                                                             \
        CHECK_TORCH_TENSOR_DEVICE(in)                                                                         \
        CHECK_TORCH_TENSOR_DEVICE(out)                                                                        \
        CHECK_TORCH_TENSOR_SAME_SIZE(in, out)                                                                 \
                                                                                                              \
        const int N = static_cast<int>(in.numel());                                                           \
        dim3      block(THREADS);                                                                             \
        dim3      grid(divUp(N, THREADS *n_elements));                                                        \
        sigmoid_##packed_type##_kernel<<<grid, block>>>(reinterpret_cast<const element_type *>(in.data_ptr()), \
                                                        reinterpret_cast<element_type *>(out.data_ptr()), N); \
    }

TORCH_BINDING_SIGMOID(f32x4, torch::kFloat32, float, 4)
TORCH_BINDING_SIGMOID(f16x2, torch::kHalf, half, 2)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(sigmoid_f32x4)
    TORCH_BINDING_COMMON_EXTENSION(sigmoid_f16x2)
}
