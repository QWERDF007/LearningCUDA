#include "common.cuh"

// 使用 2D Block (32x8) 优化可分离均值滤波：消除 1D 线程索引中的 % 和 / 除法，
// 内区像素跳过边界反射计算，并将通道循环置于内层以合并访存与边界坐标计算。

template<typename T, typename CT, int CH>
__global__ void blur_sep_h_kernel(const T *__restrict__ in, CT *__restrict__ tmp, const int ks_w, const int img_w,
                                  const int img_h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= img_w || y >= img_h)
        return;

    const int half_w   = ks_w / 2;
    const int row_base = y * img_w;
    const int out_base = (row_base + x) * CH;

    CT sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    if (x >= half_w && x < img_w - half_w)
    {
        for (int kx = -half_w; kx <= half_w; ++kx)
        {
            const int base = (row_base + x + kx) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += static_cast<CT>(__ldg(&in[base + c]));
            }
        }
    }
    else
    {
        for (int kx = -half_w; kx <= half_w; ++kx)
        {
            const int xx   = border_reflect_101_no_branch(x + kx, img_w);
            const int base = (row_base + xx) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += static_cast<CT>(__ldg(&in[base + c]));
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        tmp[out_base + c] = sums[c];
    }
}

template<typename T, typename CT, int CH>
__global__ void blur_sep_v_kernel(const CT *__restrict__ tmp, T *__restrict__ out, const int ks_w, const int ks_h,
                                  const int img_w, const int img_h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= img_w || y >= img_h)
        return;

    const int   half_h   = ks_h / 2;
    const int   out_base = (y * img_w + x) * CH;
    const float inv_area = 1.0f / static_cast<float>(ks_w * ks_h);

    CT sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    if (y >= half_h && y < img_h - half_h)
    {
        for (int ky = -half_h; ky <= half_h; ++ky)
        {
            const int base = ((y + ky) * img_w + x) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += __ldg(&tmp[base + c]);
            }
        }
    }
    else
    {
        for (int ky = -half_h; ky <= half_h; ++ky)
        {
            const int yy   = border_reflect_101_no_branch(y + ky, img_h);
            const int base = (yy * img_w + x) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += __ldg(&tmp[base + c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        out[out_base + c] = saturate_cast<T>(static_cast<float>(sums[c]) * inv_area);
    }
}

#define TORCH_BINDING_BLUR_SEP_OPT(name, th_type, element_type, cal_type)                                      \
    torch::Tensor name(torch::Tensor src, const int ksz, torch::Tensor dst, torch::Tensor tmp)                 \
    {                                                                                                          \
        CHECK_TORCH_TENSOR_DTYPE(src, (th_type))                                                               \
        CHECK_TORCH_TENSOR_DTYPE(dst, (th_type))                                                               \
        CHECK_TORCH_TENSOR_DEVICE(src)                                                                         \
        CHECK_TORCH_TENSOR_DEVICE(dst)                                                                         \
        CHECK_TORCH_TENSOR_DEVICE(tmp)                                                                         \
        const int H  = src.size(0);                                                                            \
        const int W  = src.size(1);                                                                            \
        const int CH = src.dim() == 2 ? 1 : src.size(2);                                                       \
        TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")                                                   \
        dim3 block(32, 8);                                                                                     \
        dim3 grid(divUp(W, 32), divUp(H, 8));                                                                  \
        if (CH == 1)                                                                                           \
        {                                                                                                      \
            blur_sep_h_kernel<element_type, cal_type, 1>                                                       \
                <<<grid, block>>>(reinterpret_cast<const element_type *>(src.data_ptr()),                      \
                                  reinterpret_cast<cal_type *>(tmp.data_ptr()), ksz, W, H);                    \
            blur_sep_v_kernel<element_type, cal_type, 1>                                                       \
                <<<grid, block>>>(reinterpret_cast<const cal_type *>(tmp.data_ptr()),                          \
                                  reinterpret_cast<element_type *>(dst.data_ptr()), ksz, ksz, W, H);           \
        }                                                                                                      \
        else                                                                                                   \
        {                                                                                                      \
            blur_sep_h_kernel<element_type, cal_type, 3>                                                       \
                <<<grid, block>>>(reinterpret_cast<const element_type *>(src.data_ptr()),                      \
                                  reinterpret_cast<cal_type *>(tmp.data_ptr()), ksz, W, H);                    \
            blur_sep_v_kernel<element_type, cal_type, 3>                                                       \
                <<<grid, block>>>(reinterpret_cast<const cal_type *>(tmp.data_ptr()),                          \
                                  reinterpret_cast<element_type *>(dst.data_ptr()), ksz, ksz, W, H);           \
        }                                                                                                      \
        return dst;                                                                                            \
    }

TORCH_BINDING_BLUR_SEP_OPT(blur_float, torch::kFloat32, float, float)
TORCH_BINDING_BLUR_SEP_OPT(blur_uint8_t, torch::kUInt8, uint8_t, int32_t)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(blur_float)
    TORCH_BINDING_COMMON_EXTENSION(blur_uint8_t)
}
