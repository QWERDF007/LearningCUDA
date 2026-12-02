#include "common.cuh"

// 使用 2D Block (32x8) 优化可分离高斯模糊：
// 1. float32 使用 float32 累加保持 ~1e-7 精度与最高吞吐
// 2. uint8 使用 OpenCV 对齐的 ufixedpoint16 (scale=256) 定点算术，消除与 cv2.GaussianBlur 的 1-LSB 舍入偏差

template<typename T, typename CT, typename WT, int CH, bool UFIXED_SHIFT>
__global__ void gaussian_sep_h_kernel(const T *__restrict__ src, CT *__restrict__ tmp, const WT *__restrict__ weights_x,
                                      const int radius_w, const int img_w, const int img_h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= img_w || y >= img_h)
        return;

    const int row_base = y * img_w;
    const int out_base = (row_base + x) * CH;

    CT sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    if (x >= radius_w && x < img_w - radius_w)
    {
        for (int kx = -radius_w; kx <= radius_w; ++kx)
        {
            const CT  w    = static_cast<CT>(__ldg(&weights_x[kx + radius_w]));
            const int base = (row_base + x + kx) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += static_cast<CT>(__ldg(&src[base + c])) * w;
            }
        }
    }
    else
    {
        for (int kx = -radius_w; kx <= radius_w; ++kx)
        {
            const int xx   = border_reflect_101_no_branch(x + kx, img_w);
            const CT  w    = static_cast<CT>(__ldg(&weights_x[kx + radius_w]));
            const int base = (row_base + xx) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += static_cast<CT>(__ldg(&src[base + c])) * w;
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        tmp[out_base + c] = sums[c];
    }
}

template<typename T, typename CT, typename WT, int CH, bool UFIXED_SHIFT>
__global__ void gaussian_sep_v_kernel(const CT *__restrict__ tmp, T *__restrict__ dst, const WT *__restrict__ weights_y,
                                      const int radius_h, const int img_w, const int img_h)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= img_w || y >= img_h)
        return;

    const int out_base = (y * img_w + x) * CH;

    CT sums[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) sums[c] = 0;

    if (y >= radius_h && y < img_h - radius_h)
    {
        for (int ky = -radius_h; ky <= radius_h; ++ky)
        {
            const CT  w    = static_cast<CT>(__ldg(&weights_y[ky + radius_h]));
            const int base = ((y + ky) * img_w + x) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += __ldg(&tmp[base + c]) * w;
            }
        }
    }
    else
    {
        for (int ky = -radius_h; ky <= radius_h; ++ky)
        {
            const int yy   = border_reflect_101_no_branch(y + ky, img_h);
            const CT  w    = static_cast<CT>(__ldg(&weights_y[ky + radius_h]));
            const int base = (yy * img_w + x) * CH;
#pragma unroll
            for (int c = 0; c < CH; ++c)
            {
                sums[c] += __ldg(&tmp[base + c]) * w;
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        if constexpr (UFIXED_SHIFT)
        {
            const int32_t v   = (sums[c] + (1 << 15)) >> 16;
            dst[out_base + c] = static_cast<T>(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
        else if constexpr (std::is_same_v<T, uint8_t>)
        {
            const long v      = llrint(static_cast<double>(sums[c]));
            dst[out_base + c] = static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
        else
        {
            dst[out_base + c] = saturate_cast<T>(sums[c]);
        }
    }
}

torch::Tensor gaussian_blur_float(torch::Tensor src, torch::Tensor tmp, torch::Tensor dst, const torch::Tensor wx,
                                  const torch::Tensor wy, const int ks_h, const int ks_w)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(tmp, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(wx, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(wy, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(wx)
    CHECK_TORCH_TENSOR_DEVICE(wy)

    const int H        = src.size(0);
    const int W        = src.size(1);
    const int CH       = src.dim() == 2 ? 1 : src.size(2);
    const int radius_w = ks_w / 2;
    const int radius_h = ks_h / 2;
    TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")

    dim3 block(32, 8);
    dim3 grid(divUp(W, 32), divUp(H, 8));

    if (CH == 1)
    {
        gaussian_sep_h_kernel<float, float, float, 1, false>
            <<<grid, block>>>(src.data_ptr<float>(), tmp.data_ptr<float>(), wx.data_ptr<float>(), radius_w, W, H);
        gaussian_sep_v_kernel<float, float, float, 1, false>
            <<<grid, block>>>(tmp.data_ptr<float>(), dst.data_ptr<float>(), wy.data_ptr<float>(), radius_h, W, H);
    }
    else
    {
        gaussian_sep_h_kernel<float, float, float, 3, false>
            <<<grid, block>>>(src.data_ptr<float>(), tmp.data_ptr<float>(), wx.data_ptr<float>(), radius_w, W, H);
        gaussian_sep_v_kernel<float, float, float, 3, false>
            <<<grid, block>>>(tmp.data_ptr<float>(), dst.data_ptr<float>(), wy.data_ptr<float>(), radius_h, W, H);
    }
    return dst;
}

torch::Tensor gaussian_blur_uint8_t(torch::Tensor src, torch::Tensor tmp, torch::Tensor dst, const torch::Tensor wx,
                                    const torch::Tensor wy, const int ks_h, const int ks_w)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(wx)
    CHECK_TORCH_TENSOR_DEVICE(wy)

    const int H        = src.size(0);
    const int W        = src.size(1);
    const int CH       = src.dim() == 2 ? 1 : src.size(2);
    const int radius_w = ks_w / 2;
    const int radius_h = ks_h / 2;
    TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")

    dim3 block(32, 8);
    dim3 grid(divUp(W, 32), divUp(H, 8));

    // 小卷积核 (<=9) 使用 OpenCV ufixedpoint16 (int16 weights + int32 tmp) 实现 0% 误差；
    // 大卷积核 (>9) 回退到 float64 分离权重以保持 max_diff <= 1 LSB。
    if (wx.scalar_type() == torch::kInt16)
    {
        CHECK_TORCH_TENSOR_DTYPE(tmp, torch::kInt32)
        CHECK_TORCH_TENSOR_DTYPE(wy, torch::kInt16)
        if (CH == 1)
        {
            gaussian_sep_h_kernel<uint8_t, int32_t, int16_t, 1, true><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp.data_ptr<int32_t>(), wx.data_ptr<int16_t>(), radius_w, W, H);
            gaussian_sep_v_kernel<uint8_t, int32_t, int16_t, 1, true><<<grid, block>>>(
                tmp.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), wy.data_ptr<int16_t>(), radius_h, W, H);
        }
        else
        {
            gaussian_sep_h_kernel<uint8_t, int32_t, int16_t, 3, true><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp.data_ptr<int32_t>(), wx.data_ptr<int16_t>(), radius_w, W, H);
            gaussian_sep_v_kernel<uint8_t, int32_t, int16_t, 3, true><<<grid, block>>>(
                tmp.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), wy.data_ptr<int16_t>(), radius_h, W, H);
        }
    }
    else
    {
        CHECK_TORCH_TENSOR_DTYPE(tmp, torch::kFloat64)
        CHECK_TORCH_TENSOR_DTYPE(wx, torch::kFloat64)
        CHECK_TORCH_TENSOR_DTYPE(wy, torch::kFloat64)
        if (CH == 1)
        {
            gaussian_sep_h_kernel<uint8_t, double, double, 1, false><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp.data_ptr<double>(), wx.data_ptr<double>(), radius_w, W, H);
            gaussian_sep_v_kernel<uint8_t, double, double, 1, false><<<grid, block>>>(
                tmp.data_ptr<double>(), dst.data_ptr<uint8_t>(), wy.data_ptr<double>(), radius_h, W, H);
        }
        else
        {
            gaussian_sep_h_kernel<uint8_t, double, double, 3, false><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp.data_ptr<double>(), wx.data_ptr<double>(), radius_w, W, H);
            gaussian_sep_v_kernel<uint8_t, double, double, 3, false><<<grid, block>>>(
                tmp.data_ptr<double>(), dst.data_ptr<uint8_t>(), wy.data_ptr<double>(), radius_h, W, H);
        }
    }
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(gaussian_blur_float)
    TORCH_BINDING_COMMON_EXTENSION(gaussian_blur_uint8_t)
}
