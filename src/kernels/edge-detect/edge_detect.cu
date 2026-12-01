#include "common.cuh"

// 2D ScaleAbs 卷积核（用于 Sobel / Scharr / Laplacian）：
// 使用 2D Block (32x8) 消除整除，int32 整数累加替代 float，内区像素免分支。
template<typename T, typename KT, int CH>
__global__ void filter_2D_ScaleAbs_kernel(const T *__restrict__ src, uint8_t *__restrict__ dst,
                                          const KT *__restrict__ kernel, const int ksh, const int ksw, const int H,
                                          const int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    const int half_w = ksw / 2;
    const int half_h = ksh / 2;
    const int base   = (y * W + x) * CH;

    int32_t sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    if (y >= half_h && y < H - half_h && x >= half_w && x < W - half_w)
    {
        for (int ky = -half_h; ky <= half_h; ++ky)
        {
            const int yy  = y + ky;
            const int k_y = (ky + half_h) * ksw;
            for (int kx = -half_w; kx <= half_w; ++kx)
            {
                const int32_t kval = static_cast<int32_t>(__ldg(&kernel[k_y + kx + half_w]));
                const int     pidx = (yy * W + x + kx) * CH;
#pragma unroll
                for (int c = 0; c < CH; ++c)
                {
                    sums[c] += static_cast<int32_t>(__ldg(&src[pidx + c])) * kval;
                }
            }
        }
    }
    else
    {
        for (int ky = -half_h; ky <= half_h; ++ky)
        {
            const int yy  = border_reflect_101_no_branch(y + ky, H);
            const int k_y = (ky + half_h) * ksw;
            for (int kx = -half_w; kx <= half_w; ++kx)
            {
                const int     xx   = border_reflect_101_no_branch(x + kx, W);
                const int32_t kval = static_cast<int32_t>(__ldg(&kernel[k_y + kx + half_w]));
                const int     pidx = (yy * W + xx) * CH;
#pragma unroll
                for (int c = 0; c < CH; ++c)
                {
                    sums[c] += static_cast<int32_t>(__ldg(&src[pidx + c])) * kval;
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        const int32_t v = abs(sums[c]);
        dst[base + c]   = static_cast<uint8_t>(v > 255 ? 255 : v);
    }
}

// 与 OpenCV CV_8U ufixedpoint16 比特对齐的可分离高斯水平/垂直核 (scale = 256)
template<int CH>
__global__ void gaussian_ufixed_h_kernel(const uint8_t *__restrict__ src, int32_t *__restrict__ tmp,
                                         const int16_t *__restrict__ wx, const int ksw, const int H, const int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    const int half_w = ksw / 2;
    const int row    = y * W;
    const int base   = (row + x) * CH;

    int32_t sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    for (int kx = -half_w; kx <= half_w; ++kx)
    {
        const int     xx = border_reflect_101_no_branch(x + kx, W);
        const int32_t w  = static_cast<int32_t>(__ldg(&wx[kx + half_w]));
        const int     pi = (row + xx) * CH;
#pragma unroll
        for (int c = 0; c < CH; ++c)
        {
            sums[c] += static_cast<int32_t>(__ldg(&src[pi + c])) * w;
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        tmp[base + c] = sums[c];
    }
}

template<int CH>
__global__ void gaussian_ufixed_v_kernel(const int32_t *__restrict__ tmp, uint8_t *__restrict__ dst,
                                         const int16_t *__restrict__ wy, const int ksh, const int H, const int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    const int half_h = ksh / 2;
    const int base   = (y * W + x) * CH;

    int32_t sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    for (int ky = -half_h; ky <= half_h; ++ky)
    {
        const int     yy = border_reflect_101_no_branch(y + ky, H);
        const int32_t w  = static_cast<int32_t>(__ldg(&wy[ky + half_h]));
        const int     pi = (yy * W + x) * CH;
#pragma unroll
        for (int c = 0; c < CH; ++c)
        {
            sums[c] += __ldg(&tmp[pi + c]) * w;
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        const int32_t val = (sums[c] + (1 << 15)) >> 16;
        dst[base + c]     = static_cast<uint8_t>(val < 0 ? 0 : (val > 255 ? 255 : val));
    }
}

#define TORCH_BINDING_EDGE_FILTER(name)                                                                           \
    torch::Tensor name(torch::Tensor src, torch::Tensor dst, const torch::Tensor kernel, const int ksh,           \
                       const int ksw)                                                                             \
    {                                                                                                             \
        CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)                                                              \
        CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)                                                              \
        CHECK_TORCH_TENSOR_DTYPE(kernel, torch::kInt8)                                                            \
        CHECK_TORCH_TENSOR_DEVICE(src)                                                                            \
        CHECK_TORCH_TENSOR_DEVICE(dst)                                                                            \
        CHECK_TORCH_TENSOR_DEVICE(kernel)                                                                         \
        const int H  = src.size(0);                                                                               \
        const int W  = src.size(1);                                                                               \
        const int CH = src.dim() == 2 ? 1 : src.size(2);                                                          \
        TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")                                                      \
        dim3 block(32, 8);                                                                                        \
        dim3 grid(divUp(W, 32), divUp(H, 8));                                                                     \
        if (CH == 1)                                                                                              \
            filter_2D_ScaleAbs_kernel<uint8_t, int8_t, 1>                                                         \
                <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), kernel.data_ptr<int8_t>(),    \
                                  ksh, ksw, H, W);                                                                \
        else                                                                                                      \
            filter_2D_ScaleAbs_kernel<uint8_t, int8_t, 3>                                                         \
                <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), kernel.data_ptr<int8_t>(),    \
                                  ksh, ksw, H, W);                                                                \
        return dst;                                                                                               \
    }

TORCH_BINDING_EDGE_FILTER(sobel)
TORCH_BINDING_EDGE_FILTER(scharr)
TORCH_BINDING_EDGE_FILTER(laplacian)

torch::Tensor gaussian_laplacian(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp_u8, torch::Tensor tmp_i32,
                                 const torch::Tensor gauss_w1d, const torch::Tensor lap_kernel, const int ksh,
                                 const int ksw)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp_u8, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp_i32, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(gauss_w1d, torch::kInt16)
    CHECK_TORCH_TENSOR_DTYPE(lap_kernel, torch::kInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(tmp_u8)
    CHECK_TORCH_TENSOR_DEVICE(tmp_i32)
    CHECK_TORCH_TENSOR_DEVICE(gauss_w1d)
    CHECK_TORCH_TENSOR_DEVICE(lap_kernel)

    const int H  = src.size(0);
    const int W  = src.size(1);
    const int CH = src.dim() == 2 ? 1 : src.size(2);
    const int gk = static_cast<int>(gauss_w1d.numel());
    TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")

    dim3 block(32, 8);
    dim3 grid(divUp(W, 32), divUp(H, 8));

    if (CH == 1)
    {
        gaussian_ufixed_h_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(),
                                                     gauss_w1d.data_ptr<int16_t>(), gk, H, W);
        gaussian_ufixed_v_kernel<1><<<grid, block>>>(tmp_i32.data_ptr<int32_t>(), tmp_u8.data_ptr<uint8_t>(),
                                                     gauss_w1d.data_ptr<int16_t>(), gk, H, W);
        filter_2D_ScaleAbs_kernel<uint8_t, int8_t, 1><<<grid, block>>>(
            tmp_u8.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), lap_kernel.data_ptr<int8_t>(), ksh, ksw, H, W);
    }
    else
    {
        gaussian_ufixed_h_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(),
                                                     gauss_w1d.data_ptr<int16_t>(), gk, H, W);
        gaussian_ufixed_v_kernel<3><<<grid, block>>>(tmp_i32.data_ptr<int32_t>(), tmp_u8.data_ptr<uint8_t>(),
                                                     gauss_w1d.data_ptr<int16_t>(), gk, H, W);
        filter_2D_ScaleAbs_kernel<uint8_t, int8_t, 3><<<grid, block>>>(
            tmp_u8.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), lap_kernel.data_ptr<int8_t>(), ksh, ksw, H, W);
    }
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(sobel)
    TORCH_BINDING_COMMON_EXTENSION(scharr)
    TORCH_BINDING_COMMON_EXTENSION(laplacian)
    TORCH_BINDING_COMMON_EXTENSION(gaussian_laplacian)
}
