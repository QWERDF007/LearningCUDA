#include "common.cuh"

/**
 * @brief 128-bit 向量化 float32 逐元素减法（支持任意长度）
 */
__global__ void elementwise_sub_f32x4_kernel(const float *__restrict__ a, const float *__restrict__ b,
                                             float *__restrict__ c, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 4;
    if (idx >= N)
        return;

    if (idx + 4 <= N)
    {
        const float4 pa = reinterpret_cast<const float4 *>(a)[vec_idx];
        const float4 pb = reinterpret_cast<const float4 *>(b)[vec_idx];
        float4       pc;
        pc.x                                   = pa.x - pb.x;
        pc.y                                   = pa.y - pb.y;
        pc.z                                   = pa.z - pb.z;
        pc.w                                   = pa.w - pb.w;
        reinterpret_cast<float4 *>(c)[vec_idx] = pc;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            c[i] = a[i] - b[i];
        }
    }
}

/**
 * @brief 128-bit 向量化 uint8 饱和减法（__vsubus4 SIMD，匹配 cv2.subtract，支持任意长度）
 */
__global__ void elementwise_sub_u8x16_kernel(const uint8_t *__restrict__ a, const uint8_t *__restrict__ b,
                                             uint8_t *__restrict__ c, const int N)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 16;
    if (idx >= N)
        return;

    if (idx + 16 <= N)
    {
        const uint4 pa = reinterpret_cast<const uint4 *>(a)[vec_idx];
        const uint4 pb = reinterpret_cast<const uint4 *>(b)[vec_idx];
        uint4       pc;
        pc.x                                  = __vsubus4(pa.x, pb.x);
        pc.y                                  = __vsubus4(pa.y, pb.y);
        pc.z                                  = __vsubus4(pa.z, pb.z);
        pc.w                                  = __vsubus4(pa.w, pb.w);
        reinterpret_cast<uint4 *>(c)[vec_idx] = pc;
    }
    else
    {
        for (int i = idx; i < N; ++i)
        {
            c[i] = saturate_cast<uint8_t>(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        }
    }
}

void elementwise_sub_uint8_t(torch::Tensor a, torch::Tensor b, torch::Tensor c)
{
    CHECK_TORCH_TENSOR_DTYPE(a, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(b, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(c, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(a)
    CHECK_TORCH_TENSOR_DEVICE(b)
    CHECK_TORCH_TENSOR_DEVICE(c)
    CHECK_TORCH_TENSOR_SAME_SIZE(a, b)
    CHECK_TORCH_TENSOR_SAME_SIZE(a, c)

    const int N = static_cast<int>(a.numel());
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS * 16));
    elementwise_sub_u8x16_kernel<<<grid, block>>>(a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), c.data_ptr<uint8_t>(),
                                                  N);
}

void elementwise_sub_float(torch::Tensor a, torch::Tensor b, torch::Tensor c)
{
    CHECK_TORCH_TENSOR_DTYPE(a, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(b, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(c, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(a)
    CHECK_TORCH_TENSOR_DEVICE(b)
    CHECK_TORCH_TENSOR_DEVICE(c)
    CHECK_TORCH_TENSOR_SAME_SIZE(a, b)
    CHECK_TORCH_TENSOR_SAME_SIZE(a, c)

    const int N = static_cast<int>(a.numel());
    dim3      block(THREADS);
    dim3      grid(divUp(N, THREADS * 4));
    elementwise_sub_f32x4_kernel<<<grid, block>>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(elementwise_sub_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(elementwise_sub_float)
}
