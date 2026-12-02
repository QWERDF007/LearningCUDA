#include "common.cuh"

enum class BitwiseOp
{
    AND,
    OR,
    XOR
};

template<BitwiseOp Op>
__device__ __forceinline__ uint32_t apply_bitwise_u32(const uint32_t a, const uint32_t b)
{
    if constexpr (Op == BitwiseOp::AND)
        return a & b;
    else if constexpr (Op == BitwiseOp::OR)
        return a | b;
    else
        return a ^ b;
}

template<BitwiseOp Op>
__device__ __forceinline__ uint8_t apply_bitwise_u8(const uint8_t a, const uint8_t b)
{
    if constexpr (Op == BitwiseOp::AND)
        return a & b;
    else if constexpr (Op == BitwiseOp::OR)
        return a | b;
    else
        return a ^ b;
}

/**
 * @brief 128-bit 向量化二元按位运算核函数（支持任意字节长度）
 */
template<BitwiseOp Op>
__global__ void bitwise_binary_u8x16_kernel(const uint8_t *__restrict__ src1, const uint8_t *__restrict__ src2,
                                            uint8_t *__restrict__ dst, const int total_bytes)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 16;
    if (idx >= total_bytes)
        return;

    if (idx + 16 <= total_bytes)
    {
        const uint4 a = reinterpret_cast<const uint4 *>(src1)[vec_idx];
        const uint4 b = reinterpret_cast<const uint4 *>(src2)[vec_idx];
        uint4       c;
        c.x                                     = apply_bitwise_u32<Op>(a.x, b.x);
        c.y                                     = apply_bitwise_u32<Op>(a.y, b.y);
        c.z                                     = apply_bitwise_u32<Op>(a.z, b.z);
        c.w                                     = apply_bitwise_u32<Op>(a.w, b.w);
        reinterpret_cast<uint4 *>(dst)[vec_idx] = c;
    }
    else
    {
        for (int i = idx; i < total_bytes; ++i)
        {
            dst[i] = apply_bitwise_u8<Op>(src1[i], src2[i]);
        }
    }
}

/**
 * @brief 128-bit 向量化按位取反核函数（支持任意字节长度）
 */
__global__ void bitwise_not_u8x16_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                         const int total_bytes)
{
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx     = vec_idx * 16;
    if (idx >= total_bytes)
        return;

    if (idx + 16 <= total_bytes)
    {
        const uint4 a = reinterpret_cast<const uint4 *>(src)[vec_idx];
        uint4       c;
        c.x                                     = ~a.x;
        c.y                                     = ~a.y;
        c.z                                     = ~a.z;
        c.w                                     = ~a.w;
        reinterpret_cast<uint4 *>(dst)[vec_idx] = c;
    }
    else
    {
        for (int i = idx; i < total_bytes; ++i)
        {
            dst[i] = ~src[i];
        }
    }
}

template<BitwiseOp Op>
void launch_bitwise_binary(torch::Tensor src1, torch::Tensor src2, torch::Tensor dst)
{
    CHECK_TORCH_TENSOR_DTYPE(src1, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(src2, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src1)
    CHECK_TORCH_TENSOR_DEVICE(src2)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src1, src2)
    CHECK_TORCH_TENSOR_SAME_SIZE(src1, dst)

    const int total_bytes = static_cast<int>(src1.numel());
    dim3      block(THREADS);
    dim3      grid(divUp(total_bytes, THREADS * 16));
    bitwise_binary_u8x16_kernel<Op><<<grid, block>>>(src1.data_ptr<uint8_t>(), src2.data_ptr<uint8_t>(),
                                                     dst.data_ptr<uint8_t>(), total_bytes);
}

void bitwise_and_uint8_t(torch::Tensor src1, torch::Tensor src2, torch::Tensor dst)
{
    launch_bitwise_binary<BitwiseOp::AND>(src1, src2, dst);
}

void bitwise_or_uint8_t(torch::Tensor src1, torch::Tensor src2, torch::Tensor dst)
{
    launch_bitwise_binary<BitwiseOp::OR>(src1, src2, dst);
}

void bitwise_xor_uint8_t(torch::Tensor src1, torch::Tensor src2, torch::Tensor dst)
{
    launch_bitwise_binary<BitwiseOp::XOR>(src1, src2, dst);
}

void bitwise_not_uint8_t(torch::Tensor src, torch::Tensor dst)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src, dst)

    const int total_bytes = static_cast<int>(src.numel());
    dim3      block(THREADS);
    dim3      grid(divUp(total_bytes, THREADS * 16));
    bitwise_not_u8x16_kernel<<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), total_bytes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(bitwise_and_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(bitwise_or_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(bitwise_xor_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(bitwise_not_uint8_t)
}
