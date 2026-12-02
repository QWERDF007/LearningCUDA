#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])

/**
 * @brief 128-bit 向量化 float32 逐元素加法（支持任意长度）
 */
__global__ void elementwise_add_f32x4_kernel(const float *__restrict__ a, const float *__restrict__ b,
                                             float *__restrict__ c, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const float4 reg_a = reinterpret_cast<const float4 *>(a)[vec_idx];
        const float4 reg_b = reinterpret_cast<const float4 *>(b)[vec_idx];
        float4       reg_c;
        reg_c.x                                = reg_a.x + reg_b.x;
        reg_c.y                                = reg_a.y + reg_b.y;
        reg_c.z                                = reg_a.z + reg_b.z;
        reg_c.w                                = reg_a.w + reg_b.w;
        reinterpret_cast<float4 *>(c)[vec_idx] = reg_c;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            c[i] = a[i] + b[i];
        }
    }
}

/**
 * @brief 128-bit 向量化 float16 逐元素加法（支持任意长度）
 */
__global__ void elementwise_add_f16x8_pack_kernel(const half *__restrict__ a, const half *__restrict__ b,
                                                  half *__restrict__ c, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 8;
    if (idx >= N)
        return;

    if (idx + 8 <= N)
    {
        half pack_a[8], pack_b[8], pack_c[8];
        LDST128BITS(pack_a[0]) = *reinterpret_cast<const float4 *>(a + idx);
        LDST128BITS(pack_b[0]) = *reinterpret_cast<const float4 *>(b + idx);
#pragma unroll
        for (int i = 0; i < 8; i += 2)
        {
            HALF2(pack_c[i]) = __hadd2(HALF2(pack_a[i]), HALF2(pack_b[i]));
        }
        *reinterpret_cast<float4 *>(c + idx) = LDST128BITS(pack_c[0]);
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            c[i] = __hadd(a[i], b[i]);
        }
    }
}

/**
 * @brief 128-bit 向量化 uint8 逐元素加法（__vadd4 SIMD，支持任意长度）
 */
__global__ void elementwise_add_u8x16_pack_kernel(const uint8_t *__restrict__ a, const uint8_t *__restrict__ b,
                                                  uint8_t *__restrict__ c, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 16;
    if (idx >= N)
        return;

    if (idx + 16 <= N)
    {
        const uint4 va = reinterpret_cast<const uint4 *>(a)[vec_idx];
        const uint4 vb = reinterpret_cast<const uint4 *>(b)[vec_idx];
        uint4       vc;
        vc.x                                   = __vadd4(va.x, vb.x);
        vc.y                                   = __vadd4(va.y, vb.y);
        vc.z                                   = __vadd4(va.z, vb.z);
        vc.w                                   = __vadd4(va.w, vb.w);
        reinterpret_cast<uint4 *>(c)[vec_idx] = vc;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            c[i] = a[i] + b[i];
        }
    }
}

#define TORCH_BINDING_ELEM_ADD(packed_type, torch_type, element_type, n_elements)                               \
    void elementwise_add_##packed_type(torch::Tensor a, torch::Tensor b, torch::Tensor c)                       \
    {                                                                                                           \
        CHECK_TORCH_TENSOR_DTYPE(a, torch_type)                                                                 \
        CHECK_TORCH_TENSOR_DTYPE(b, torch_type)                                                                 \
        CHECK_TORCH_TENSOR_DTYPE(c, torch_type)                                                                 \
        CHECK_TORCH_TENSOR_DEVICE(a)                                                                            \
        CHECK_TORCH_TENSOR_DEVICE(b)                                                                            \
        CHECK_TORCH_TENSOR_DEVICE(c)                                                                            \
        CHECK_TORCH_TENSOR_SAME_SIZE(a, b)                                                                      \
        CHECK_TORCH_TENSOR_SAME_SIZE(a, c)                                                                      \
                                                                                                                \
        const int N = static_cast<int>(a.numel());                                                              \
        dim3      block(THREADS);                                                                               \
        dim3      grid(divUp(N, THREADS *n_elements));                                                          \
        elementwise_add_##packed_type##_kernel<<<grid, block>>>(reinterpret_cast<const element_type *>(a.data_ptr()), \
                                                                reinterpret_cast<const element_type *>(b.data_ptr()), \
                                                                reinterpret_cast<element_type *>(c.data_ptr()), N);   \
    }

TORCH_BINDING_ELEM_ADD(f32x4, torch::kFloat32, float, 4)
TORCH_BINDING_ELEM_ADD(f16x8_pack, torch::kHalf, half, 8)
TORCH_BINDING_ELEM_ADD(u8x16_pack, torch::kUInt8, uint8_t, 16)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f32x4)
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_f16x8_pack)
    TORCH_BINDING_COMMON_EXTENSION(elementwise_add_u8x16_pack)
}
