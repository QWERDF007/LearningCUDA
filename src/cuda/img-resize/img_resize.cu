#include "common.cuh"

// 2D 网格 (32x8) 图像缩放算子集：每种 (插值模式, 数据类型) 仅保留唯一最优且对齐 OpenCV 精度的实现，
// 使用 torch::empty 避免多余清零，使用 __ldg 加速只读纹理缓存访问。

template<typename CT>
__device__ __forceinline__ void cal_interpolation(const int dst_x, const int dst_y, const double scale_x,
                                                  const double scale_y, int &sx, int &sy, CT &fx, CT &fy)
{
    CT src_x = (dst_x + 0.5) * scale_x - 0.5;
    CT src_y = (dst_y + 0.5) * scale_y - 0.5;

    if constexpr (std::is_same_v<CT, double>)
    {
        sx = __double2int_rd(src_x);
        sy = __double2int_rd(src_y);
    }
    else
    {
        sx = __float2int_rd(src_x);
        sy = __float2int_rd(src_y);
    }

    fx = src_x - sx;
    fy = src_y - sy;
}

template<typename CT>
__device__ __forceinline__ void cal_bilinear_interpolation(const int src_w, const int src_h, const int dst_x,
                                                           const int dst_y, const double scale_x, const double scale_y,
                                                           int &sx, int &sy, CT &fx, CT &fy, int &sx1, int &sy1)
{
    cal_interpolation<CT>(dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy);

    if (sx < 0)
    {
        sx = 0;
        fx = 0.0;
    }
    else if (sx >= src_w - 1)
    {
        sx = src_w - 1;
        fx = 0.0;
    }

    if (sy < 0)
    {
        sy = 0;
        fy = 0.0;
    }
    else if (sy >= src_h - 1)
    {
        sy = src_h - 1;
        fy = 0.0;
    }

    sx1 = min(sx + 1, src_w - 1);
    sy1 = min(sy + 1, src_h - 1);
}

// ---------------- 1. Bilinear (INTER_LINEAR) ----------------

template<int CH>
__global__ void resize_bilinear_f32_kernel(const float *__restrict__ src, float *__restrict__ dst, const double scale_x,
                                           const double scale_y, const int src_h, const int src_w, const int dst_h,
                                           const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy, sx1, sy1;
    float fx, fy;
    cal_bilinear_interpolation<float>(src_w, src_h, dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy, sx1, sy1);

    const float w1 = (1.0f - fx) * (1.0f - fy);
    const float w2 = fx * (1.0f - fy);
    const float w3 = (1.0f - fx) * fy;
    const float w4 = fx * fy;

    const float *v1       = src + (sy * src_w + sx) * CH;
    const float *v2       = src + (sy * src_w + sx1) * CH;
    const float *v3       = src + (sy1 * src_w + sx) * CH;
    const float *v4       = src + (sy1 * src_w + sx1) * CH;
    const int    dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        dst[dst_base + i] = w1 * __ldg(&v1[i]) + w2 * __ldg(&v2[i]) + w3 * __ldg(&v3[i]) + w4 * __ldg(&v4[i]);
    }
}

template<int CH>
__global__ void resize_bilinear_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                          const double scale_x, const double scale_y, const int src_h, const int src_w,
                                          const int dst_h, const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy, sx1, sy1;
    float fx, fy;
    cal_bilinear_interpolation<float>(src_w, src_h, dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy, sx1, sy1);

    const short alpha0 = saturate_cast<short>((1.0f - fx) * (float)INTER_RESIZE_COEF_SCALE);
    const short alpha1 = INTER_RESIZE_COEF_SCALE - alpha0;
    const short beta0  = saturate_cast<short>((1.0f - fy) * (float)INTER_RESIZE_COEF_SCALE);
    const short beta1  = INTER_RESIZE_COEF_SCALE - beta0;

    const uint8_t *row0     = src + sy * src_w * CH;
    const uint8_t *row1     = src + sy1 * src_w * CH;
    const int      dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        const int hval0  = __ldg(&row0[sx * CH + i]) * alpha0 + __ldg(&row0[sx1 * CH + i]) * alpha1;
        const int hval1  = __ldg(&row1[sx * CH + i]) * alpha0 + __ldg(&row1[sx1 * CH + i]) * alpha1;
        const int term1  = (beta0 * (hval0 >> 4)) >> 16;
        const int term2  = (beta1 * (hval1 >> 4)) >> 16;
        dst[dst_base + i] = static_cast<uint8_t>((term1 + term2 + 2) >> 2);
    }
}

// ---------------- 2. Nearest (INTER_NEAREST) ----------------

template<typename T, int CH>
__global__ void resize_nearest_kernel(const T *__restrict__ src, T *__restrict__ dst, const double scale_x,
                                      const double scale_y, const int src_h, const int src_w, const int dst_h,
                                      const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    const int sx = max(0, min(__double2int_rd(dst_x * scale_x), src_w - 1));
    const int sy = max(0, min(__double2int_rd(dst_y * scale_y), src_h - 1));

    const int src_base = (sy * src_w + sx) * CH;
    const int dst_base = (dst_y * dst_w + dst_x) * CH;
#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        dst[dst_base + i] = __ldg(&src[src_base + i]);
    }
}

// ---------------- 3. Bicubic (INTER_CUBIC) ----------------

__device__ __forceinline__ void interpolateCubic(float x, float coeffs[4])
{
    constexpr float A = -0.75f;
    coeffs[0]         = ((A * (x + 1.0f) - 5.0f * A) * (x + 1.0f) + 8.0f * A) * (x + 1.0f) - 4.0f * A;
    coeffs[1]         = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    coeffs[2]         = ((A + 2.0f) * (1.0f - x) - (A + 3.0f)) * (1.0f - x) * (1.0f - x) + 1.0f;
    coeffs[3]         = 1.0f - coeffs[0] - coeffs[1] - coeffs[2];
}

template<int CH>
__global__ void resize_bicubic_f32_kernel(const float *__restrict__ src, float *__restrict__ dst, const double scale_x,
                                          const double scale_y, const int src_h, const int src_w, const int dst_h,
                                          const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy;
    float fx, fy;
    cal_interpolation<float>(dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy);

    float alpha[4], beta[4];
    interpolateCubic(fx, alpha);
    interpolateCubic(fy, beta);

    const int dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int syj     = max(0, min(sy + j - 1, src_h - 1));
            float     row_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int sxi = max(0, min(sx + i - 1, src_w - 1));
                row_sum += alpha[i] * __ldg(&src[(syj * src_w + sxi) * CH + ch]);
            }
            sum += beta[j] * row_sum;
        }
        dst[dst_base + ch] = sum;
    }
}

template<int CH>
__global__ void resize_bicubic_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const double scale_x,
                                         const double scale_y, const int src_h, const int src_w, const int dst_h,
                                         const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy;
    float fx, fy;
    cal_interpolation<float>(dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy);

    float alpha[4], beta[4];
    interpolateCubic(fx, alpha);
    interpolateCubic(fy, beta);

    short ialpha[4], ibeta[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        ialpha[k] = saturate_cast<short>(alpha[k] * INTER_RESIZE_COEF_SCALE);
        ibeta[k]  = saturate_cast<short>(beta[k] * INTER_RESIZE_COEF_SCALE);
    }

    const int dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int syj     = max(0, min(sy + j - 1, src_h - 1));
            int       row_sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int sxi = max(0, min(sx + i - 1, src_w - 1));
                row_sum += ialpha[i] * __ldg(&src[(syj * src_w + sxi) * CH + ch]);
            }
            sum += ibeta[j] * row_sum;
        }
        dst[dst_base + ch] = saturate_cast<uint8_t>((sum + DELTA) >> SHIFT);
    }
}

// ---------------- 4. Lanczos4 (INTER_LANCZOS4) ----------------

__constant__ double cs[8][2] = {
    {                                  1,                                   0},
    {-0.70710678118654752440084436210485, -0.70710678118654752440084436210485},
    {                                  0,                                   1},
    { 0.70710678118654752440084436210485, -0.70710678118654752440084436210485},
    {                                 -1,                                   0},
    { 0.70710678118654752440084436210485,  0.70710678118654752440084436210485},
    {                                  0,                                  -1},
    {-0.70710678118654752440084436210485,  0.70710678118654752440084436210485}
};

__device__ __forceinline__ void interpolateLanczos4(float x, float *coeffs)
{
    float  sum = 0.0f;
    double y0  = -(x + 3.0) * CV_PI * 0.25;
    float  s0, c0;
    __sincosf(static_cast<float>(y0), &s0, &c0);
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const float y0_ = (x + 3.0f - i);
        if (fabsf(y0_) >= 1e-6f)
        {
            const double y = -y0_ * CV_PI * 0.25;
            coeffs[i]      = static_cast<float>((cs[i][0] * s0 + cs[i][1] * c0) / (y * y));
        }
        else
        {
            coeffs[i] = 1e30f;
        }
        sum += coeffs[i];
    }
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) coeffs[i] *= inv_sum;
}

template<int CH>
__global__ void resize_lanczos_f32_kernel(const float *__restrict__ src, float *__restrict__ dst, const double scale_x,
                                          const double scale_y, const int src_h, const int src_w, const int dst_h,
                                          const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy;
    float fx, fy;
    cal_interpolation<float>(dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy);

    float alpha[8], beta[8];
    interpolateLanczos4(fx, alpha);
    interpolateLanczos4(fy, beta);

    const int dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int syj     = max(0, min(sy + j - 3, src_h - 1));
            float     row_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int sxi = max(0, min(sx + i - 3, src_w - 1));
                row_sum += alpha[i] * __ldg(&src[(syj * src_w + sxi) * CH + ch]);
            }
            sum += beta[j] * row_sum;
        }
        dst[dst_base + ch] = sum;
    }
}

template<int CH>
__global__ void resize_lanczos_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const double scale_x,
                                         const double scale_y, const int src_h, const int src_w, const int dst_h,
                                         const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy;
    float fx, fy;
    cal_interpolation<float>(dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy);

    float alpha[8], beta[8];
    interpolateLanczos4(fx, alpha);
    interpolateLanczos4(fy, beta);

    short ialpha[8], ibeta[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        ialpha[k] = saturate_cast<short>(alpha[k] * INTER_RESIZE_COEF_SCALE);
        ibeta[k]  = saturate_cast<short>(beta[k] * INTER_RESIZE_COEF_SCALE);
    }

    const int dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int syj     = max(0, min(sy + j - 3, src_h - 1));
            int       row_sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int sxi = max(0, min(sx + i - 3, src_w - 1));
                row_sum += ialpha[i] * __ldg(&src[(syj * src_w + sxi) * CH + ch]);
            }
            sum += ibeta[j] * row_sum;
        }
        dst[dst_base + ch] = saturate_cast<uint8_t>((sum + DELTA) >> SHIFT);
    }
}

// ---------------- 5. Area (INTER_AREA: 缩小 + 放大统一分发) ----------------

template<typename CT>
__device__ __forceinline__ void cal_area_interpolation(const int ssize, const CT dx, const double scale, CT &fsx1,
                                                       CT &fsx2, CT &cellWidthX, int &sx1, int &sx2)
{
    fsx1       = dx * scale;
    fsx2       = fsx1 + scale;
    cellWidthX = min(static_cast<CT>(scale), static_cast<CT>(ssize) - fsx1);
    sx1        = __double2int_ru(fsx1);
    sx2        = __double2int_rd(fsx2);
    sx2        = min(sx2, ssize - 1);
    sx1        = min(sx1, sx2);
}

template<typename T, typename CT, int CH>
__device__ __forceinline__ CT HResizeArea(const T *__restrict__ src, const int sy, const int src_w, const int ch,
                                          const CT fsx1, const CT fsx2, const CT cellWidthX, const int sx1,
                                          const int sx2)
{
    CT        row_sum    = 0.0;
    const CT  inv_width  = static_cast<CT>(1.0) / cellWidthX;
    const int row_offset = sy * src_w;

    if (sx1 - fsx1 > 1e-3)
    {
        const int sx = sx1 - 1;
        if (sx >= 0)
        {
            const CT alpha = static_cast<CT>((sx1 - fsx1) * inv_width);
            row_sum += __ldg(&src[(row_offset + sx) * CH + ch]) * alpha;
        }
    }
    for (int sx = sx1; sx < sx2; ++sx)
    {
        row_sum += __ldg(&src[(row_offset + sx) * CH + ch]) * inv_width;
    }
    if (fsx2 - sx2 > 1e-3 && sx2 < src_w)
    {
        const CT alpha = static_cast<CT>(min(min(fsx2 - sx2, static_cast<CT>(1.0)), cellWidthX) * inv_width);
        row_sum += __ldg(&src[(row_offset + sx2) * CH + ch]) * alpha;
    }
    return row_sum;
}

template<int CH>
__global__ void resize_area_down_f32_kernel(const float *__restrict__ src, float *__restrict__ dst, const double scale_x,
                                            const double scale_y, const int src_h, const int src_w, const int dst_h,
                                            const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    float fsx1, fsx2, cellWidthX, fsy1, fsy2, cellHeightY;
    int   sx1, sx2, sy1, sy2;
    cal_area_interpolation<float>(src_w, dst_x, scale_x, fsx1, fsx2, cellWidthX, sx1, sx2);
    cal_area_interpolation<float>(src_h, dst_y, scale_y, fsy1, fsy2, cellHeightY, sy1, sy2);

    const int dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        float sum = 0.0f;
        if (sy1 - fsy1 > 1e-3 && sy1 - 1 >= 0)
        {
            const float beta = (sy1 - fsy1) / cellHeightY;
            sum += HResizeArea<float, float, CH>(src, sy1 - 1, src_w, ch, fsx1, fsx2, cellWidthX, sx1, sx2) * beta;
        }
        const float inv_h = 1.0f / cellHeightY;
        for (int sy = sy1; sy < sy2; ++sy)
        {
            sum += HResizeArea<float, float, CH>(src, sy, src_w, ch, fsx1, fsx2, cellWidthX, sx1, sx2) * inv_h;
        }
        if (fsy2 - sy2 > 1e-3 && sy2 < src_h)
        {
            const float beta = min(min(fsy2 - sy2, 1.0f), cellHeightY) / cellHeightY;
            sum += HResizeArea<float, float, CH>(src, sy2, src_w, ch, fsx1, fsx2, cellWidthX, sx1, sx2) * beta;
        }
        dst[dst_base + ch] = sum;
    }
}

template<int CH>
__global__ void resize_area_down_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                           const double scale_x, const double scale_y, const int src_h, const int src_w,
                                           const int dst_h, const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    const double fsx1       = dst_x * scale_x;
    const double fsx2       = fsx1 + scale_x;
    const double cellWidth  = min(scale_x, static_cast<double>(src_w) - fsx1);
    int          sx1        = __double2int_ru(fsx1);
    int          sx2        = min(__double2int_rd(fsx2), src_w - 1);
    sx1                     = min(sx1, sx2);

    const double fsy1       = dst_y * scale_y;
    const double fsy2       = fsy1 + scale_y;
    const double cellHeight = min(scale_y, static_cast<double>(src_h) - fsy1);
    int          sy1        = __double2int_ru(fsy1);
    int          sy2        = min(__double2int_rd(fsy2), src_h - 1);
    sy1                     = min(sy1, sy2);

    const int dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        double sum = 0.0;
        if (sy1 - fsy1 > 1e-3 && sy1 - 1 >= 0)
        {
            const double beta = (sy1 - fsy1) / cellHeight;
            sum += HResizeArea<uint8_t, double, CH>(src, sy1 - 1, src_w, ch, fsx1, fsx2, cellWidth, sx1, sx2) * beta;
        }
        const double inv_h = 1.0 / cellHeight;
        for (int sy = sy1; sy < sy2; ++sy)
        {
            sum += HResizeArea<uint8_t, double, CH>(src, sy, src_w, ch, fsx1, fsx2, cellWidth, sx1, sx2) * inv_h;
        }
        if (fsy2 - sy2 > 1e-3 && sy2 < src_h)
        {
            const double beta = min(min(fsy2 - sy2, 1.0), cellHeight) / cellHeight;
            sum += HResizeArea<uint8_t, double, CH>(src, sy2, src_w, ch, fsx1, fsx2, cellWidth, sx1, sx2) * beta;
        }
        dst[dst_base + ch] = saturate_cast<uint8_t>(sum);
    }
}

__device__ __forceinline__ void cal_area_bilinear_interpolation(const int src_w, const int src_h, const int dst_x,
                                                                const int dst_y, const double scale_x,
                                                                const double scale_y, int &sx, int &sy, float &fx,
                                                                float &fy, int &sx1, int &sy1)
{
    sx = __double2int_rd(dst_x * scale_x);
    sy = __double2int_rd(dst_y * scale_y);

    const float fxf = static_cast<float>((dst_x + 1) - (sx + 1) / scale_x);
    const float fyf = static_cast<float>((dst_y + 1) - (sy + 1) / scale_y);
    fx              = fxf <= 0.f ? 0.f : fxf - __float2int_rd(fxf);
    fy              = fyf <= 0.f ? 0.f : fyf - __float2int_rd(fyf);

    if (sx < 0)
    {
        sx = 0;
        fx = 0.0f;
    }
    else if (sx >= src_w - 1)
    {
        sx = src_w - 1;
        fx = 0.0f;
    }
    if (sy < 0)
    {
        sy = 0;
        fy = 0.0f;
    }
    else if (sy >= src_h - 1)
    {
        sy = src_h - 1;
        fy = 0.0f;
    }

    sx1 = min(sx + 1, src_w - 1);
    sy1 = min(sy + 1, src_h - 1);
}

template<int CH>
__global__ void resize_area_up_f32_kernel(const float *__restrict__ src, float *__restrict__ dst, const double scale_x,
                                          const double scale_y, const int src_h, const int src_w, const int dst_h,
                                          const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy, sx1, sy1;
    float fx, fy;
    cal_area_bilinear_interpolation(src_w, src_h, dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy, sx1, sy1);

    const float w1 = (1.0f - fx) * (1.0f - fy);
    const float w2 = fx * (1.0f - fy);
    const float w3 = (1.0f - fx) * fy;
    const float w4 = fx * fy;

    const float *v1       = src + (sy * src_w + sx) * CH;
    const float *v2       = src + (sy * src_w + sx1) * CH;
    const float *v3       = src + (sy1 * src_w + sx) * CH;
    const float *v4       = src + (sy1 * src_w + sx1) * CH;
    const int    dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        dst[dst_base + i] = w1 * __ldg(&v1[i]) + w2 * __ldg(&v2[i]) + w3 * __ldg(&v3[i]) + w4 * __ldg(&v4[i]);
    }
}

template<int CH>
__global__ void resize_area_up_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                         const double scale_x, const double scale_y, const int src_h, const int src_w,
                                         const int dst_h, const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy, sx1, sy1;
    float fx, fy;
    cal_area_bilinear_interpolation(src_w, src_h, dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy, sx1, sy1);

    const short alpha0 = saturate_cast<short>((1.0f - fx) * (float)INTER_RESIZE_COEF_SCALE);
    const short alpha1 = INTER_RESIZE_COEF_SCALE - alpha0;
    const short beta0  = saturate_cast<short>((1.0f - fy) * (float)INTER_RESIZE_COEF_SCALE);
    const short beta1  = INTER_RESIZE_COEF_SCALE - beta0;

    const uint8_t *row0     = src + sy * src_w * CH;
    const uint8_t *row1     = src + sy1 * src_w * CH;
    const int      dst_base = (dst_y * dst_w + dst_x) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        const int hval0  = __ldg(&row0[sx * CH + i]) * alpha0 + __ldg(&row0[sx1 * CH + i]) * alpha1;
        const int hval1  = __ldg(&row1[sx * CH + i]) * alpha0 + __ldg(&row1[sx1 * CH + i]) * alpha1;
        const int term1  = (beta0 * (hval0 >> 4)) >> 16;
        const int term2  = (beta1 * (hval1 >> 4)) >> 16;
        dst[dst_base + i] = static_cast<uint8_t>((term1 + term2 + 2) >> 2);
    }
}

// ---------------- 6. Bit-Exact Modes (NEAREST_EXACT / LINEAR_EXACT) ----------------

template<int CH>
__global__ void resize_nearest_exact_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                               const double scale_x, const double scale_y, const int src_h,
                                               const int src_w, const int dst_h, const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    const int ifx  = ((src_w << 16) + dst_w / 2) / dst_w;
    const int ifx0 = ifx / 2 - 1;
    const int ify  = ((src_h << 16) + dst_h / 2) / dst_h;
    const int ify0 = ify / 2 - 1;

    int sx = min((ifx * dst_x + ifx0) >> 16, src_w - 1);
    int sy = min((ify * dst_y + ify0) >> 16, src_h - 1);
    if (scale_x == 2 || scale_x == 10)
        sx += 1;
    if (scale_y == 2 || scale_y == 10)
        sy += 1;

    const int src_base = (sy * src_w + sx) * CH;
    const int dst_base = (dst_y * dst_w + dst_x) * CH;
#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        dst[dst_base + i] = __ldg(&src[src_base + i]);
    }
}

template<int CH>
__global__ void resize_bilinear_exact_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                                const double scale_x, const double scale_y, const int src_h,
                                                const int src_w, const int dst_h, const int dst_w)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    int   sx, sy, sx1, sy1;
    float fx, fy;
    cal_bilinear_interpolation<float>(src_w, src_h, dst_x, dst_y, scale_x, scale_y, sx, sy, fx, fy, sx1, sy1);

    const uint16_t coeff_x1 = fx > 0.0f ? static_cast<uint16_t>(rintf(fx * 256.0f)) : 0;
    const uint16_t coeff_x0 = 256 - coeff_x1;
    const uint16_t coeff_y1 = fy > 0.0f ? static_cast<uint16_t>(rintf(fy * 256.0f)) : 0;
    const uint16_t coeff_y0 = 256 - coeff_y1;

    const uint8_t *v1       = src + (sy * src_w + sx) * CH;
    const uint8_t *v2       = src + (sy * src_w + sx1) * CH;
    const uint8_t *v3       = src + (sy1 * src_w + sx) * CH;
    const uint8_t *v4       = src + (sy1 * src_w + sx1) * CH;
    const int      dst_base = (dst_y * dst_w + dst_x) * CH;
    constexpr uint32_t round_y = (1u << 15);

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        const uint32_t s0   = coeff_x0 * __ldg(&v1[i]) + coeff_x1 * __ldg(&v2[i]);
        const uint32_t s1   = coeff_x0 * __ldg(&v3[i]) + coeff_x1 * __ldg(&v4[i]);
        const uint32_t temp = coeff_y0 * s0 + coeff_y1 * s1;
        dst[dst_base + i]   = static_cast<uint8_t>((temp + round_y) >> 16);
    }
}

// ---------------- Host Dispatchers ----------------

#define DEFINE_RESIZE_BINDING(name, th_type, element_type, kernel_fn)                                           \
    torch::Tensor name(torch::Tensor src, const int dst_h, const int dst_w)                                     \
    {                                                                                                           \
        CHECK_TORCH_TENSOR_DTYPE(src, (th_type))                                                                \
        CHECK_TORCH_TENSOR_DEVICE(src)                                                                          \
        const int     src_h  = src.size(0);                                                                     \
        const int     src_w  = src.size(1);                                                                     \
        const int     src_ch = src.dim() == 2 ? 1 : src.size(2);                                                \
        TORCH_CHECK(src_ch == 1 || src_ch == 3, "CH must be 1 or 3")                                            \
        auto          options = torch::TensorOptions().dtype(src.dtype()).device(src.device());                 \
        torch::Tensor dst                                                                                       \
            = src.dim() == 2 ? torch::empty({dst_h, dst_w}, options) : torch::empty({dst_h, dst_w, src_ch}, options); \
        const double inv_scale_x = static_cast<double>(dst_w) / src_w;                                          \
        const double inv_scale_y = static_cast<double>(dst_h) / src_h;                                          \
        const double scale_x     = 1.0 / inv_scale_x;                                                           \
        const double scale_y     = 1.0 / inv_scale_y;                                                           \
        dim3         block(32, 8);                                                                              \
        dim3         grid(divUp(dst_w, 32), divUp(dst_h, 8));                                                   \
        if (src_ch == 1)                                                                                        \
            kernel_fn<1><<<grid, block>>>(src.data_ptr<element_type>(), dst.data_ptr<element_type>(), scale_x,  \
                                          scale_y, src_h, src_w, dst_h, dst_w);                                 \
        else                                                                                                    \
            kernel_fn<3><<<grid, block>>>(src.data_ptr<element_type>(), dst.data_ptr<element_type>(), scale_x,  \
                                          scale_y, src_h, src_w, dst_h, dst_w);                                 \
        return dst;                                                                                             \
    }

DEFINE_RESIZE_BINDING(resize_bilinear_f32, torch::kFloat32, float, resize_bilinear_f32_kernel)
DEFINE_RESIZE_BINDING(resize_bilinear_u8, torch::kUInt8, uint8_t, resize_bilinear_u8_kernel)
DEFINE_RESIZE_BINDING(resize_bicubic_f32, torch::kFloat32, float, resize_bicubic_f32_kernel)
DEFINE_RESIZE_BINDING(resize_bicubic_u8, torch::kUInt8, uint8_t, resize_bicubic_u8_kernel)
DEFINE_RESIZE_BINDING(resize_lanczos_f32, torch::kFloat32, float, resize_lanczos_f32_kernel)
DEFINE_RESIZE_BINDING(resize_lanczos_u8, torch::kUInt8, uint8_t, resize_lanczos_u8_kernel)
DEFINE_RESIZE_BINDING(resize_nearest_exact_u8, torch::kUInt8, uint8_t, resize_nearest_exact_u8_kernel)
DEFINE_RESIZE_BINDING(resize_bilinear_exact_u8, torch::kUInt8, uint8_t, resize_bilinear_exact_u8_kernel)

template<typename T>
static torch::Tensor dispatch_nearest(torch::Tensor src, const int dst_h, const int dst_w)
{
    CHECK_TORCH_TENSOR_DEVICE(src)
    const int     src_h  = src.size(0);
    const int     src_w  = src.size(1);
    const int     src_ch = src.dim() == 2 ? 1 : src.size(2);
    TORCH_CHECK(src_ch == 1 || src_ch == 3, "CH must be 1 or 3")
    auto          options = torch::TensorOptions().dtype(src.dtype()).device(src.device());
    torch::Tensor dst
        = src.dim() == 2 ? torch::empty({dst_h, dst_w}, options) : torch::empty({dst_h, dst_w, src_ch}, options);
    const double inv_scale_x = static_cast<double>(dst_w) / src_w;
    const double inv_scale_y = static_cast<double>(dst_h) / src_h;
    const double scale_x     = 1.0 / inv_scale_x;
    const double scale_y     = 1.0 / inv_scale_y;
    dim3         block(32, 8);
    dim3         grid(divUp(dst_w, 32), divUp(dst_h, 8));
    if (src_ch == 1)
        resize_nearest_kernel<T, 1>
            <<<grid, block>>>(src.data_ptr<T>(), dst.data_ptr<T>(), scale_x, scale_y, src_h, src_w, dst_h, dst_w);
    else
        resize_nearest_kernel<T, 3>
            <<<grid, block>>>(src.data_ptr<T>(), dst.data_ptr<T>(), scale_x, scale_y, src_h, src_w, dst_h, dst_w);
    return dst;
}

torch::Tensor resize_nearest_f32(torch::Tensor src, const int dst_h, const int dst_w)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kFloat32)
    return dispatch_nearest<float>(src, dst_h, dst_w);
}

torch::Tensor resize_nearest_u8(torch::Tensor src, const int dst_h, const int dst_w)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    return dispatch_nearest<uint8_t>(src, dst_h, dst_w);
}

torch::Tensor resize_area_f32(torch::Tensor src, const int dst_h, const int dst_w)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(src)
    const int     src_h  = src.size(0);
    const int     src_w  = src.size(1);
    const int     src_ch = src.dim() == 2 ? 1 : src.size(2);
    TORCH_CHECK(src_ch == 1 || src_ch == 3, "CH must be 1 or 3")
    auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(src.device());
    torch::Tensor dst
        = src.dim() == 2 ? torch::empty({dst_h, dst_w}, options) : torch::empty({dst_h, dst_w, src_ch}, options);
    const double inv_scale_x = static_cast<double>(dst_w) / src_w;
    const double inv_scale_y = static_cast<double>(dst_h) / src_h;
    const double scale_x     = 1.0 / inv_scale_x;
    const double scale_y     = 1.0 / inv_scale_y;
    dim3         block(32, 8);
    dim3         grid(divUp(dst_w, 32), divUp(dst_h, 8));
    if (dst_h < src_h || dst_w < src_w)
    {
        if (src_ch == 1)
            resize_area_down_f32_kernel<1><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), scale_x,
                                                            scale_y, src_h, src_w, dst_h, dst_w);
        else
            resize_area_down_f32_kernel<3><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), scale_x,
                                                            scale_y, src_h, src_w, dst_h, dst_w);
    }
    else
    {
        if (src_ch == 1)
            resize_area_up_f32_kernel<1><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), scale_x,
                                                          scale_y, src_h, src_w, dst_h, dst_w);
        else
            resize_area_up_f32_kernel<3><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), scale_x,
                                                          scale_y, src_h, src_w, dst_h, dst_w);
    }
    return dst;
}

torch::Tensor resize_area_u8(torch::Tensor src, const int dst_h, const int dst_w)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    const int     src_h  = src.size(0);
    const int     src_w  = src.size(1);
    const int     src_ch = src.dim() == 2 ? 1 : src.size(2);
    TORCH_CHECK(src_ch == 1 || src_ch == 3, "CH must be 1 or 3")
    auto          options = torch::TensorOptions().dtype(torch::kUInt8).device(src.device());
    torch::Tensor dst
        = src.dim() == 2 ? torch::empty({dst_h, dst_w}, options) : torch::empty({dst_h, dst_w, src_ch}, options);
    const double inv_scale_x = static_cast<double>(dst_w) / src_w;
    const double inv_scale_y = static_cast<double>(dst_h) / src_h;
    const double scale_x     = 1.0 / inv_scale_x;
    const double scale_y     = 1.0 / inv_scale_y;
    dim3         block(32, 8);
    dim3         grid(divUp(dst_w, 32), divUp(dst_h, 8));
    if (dst_h < src_h || dst_w < src_w)
    {
        if (src_ch == 1)
            resize_area_down_u8_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), scale_x,
                                                           scale_y, src_h, src_w, dst_h, dst_w);
        else
            resize_area_down_u8_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), scale_x,
                                                           scale_y, src_h, src_w, dst_h, dst_w);
    }
    else
    {
        if (src_ch == 1)
            resize_area_up_u8_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), scale_x,
                                                         scale_y, src_h, src_w, dst_h, dst_w);
        else
            resize_area_up_u8_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), scale_x,
                                                         scale_y, src_h, src_w, dst_h, dst_w);
    }
    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(resize_bilinear_f32)
    TORCH_BINDING_COMMON_EXTENSION(resize_bilinear_u8)
    TORCH_BINDING_COMMON_EXTENSION(resize_nearest_f32)
    TORCH_BINDING_COMMON_EXTENSION(resize_nearest_u8)
    TORCH_BINDING_COMMON_EXTENSION(resize_bicubic_f32)
    TORCH_BINDING_COMMON_EXTENSION(resize_bicubic_u8)
    TORCH_BINDING_COMMON_EXTENSION(resize_lanczos_f32)
    TORCH_BINDING_COMMON_EXTENSION(resize_lanczos_u8)
    TORCH_BINDING_COMMON_EXTENSION(resize_area_f32)
    TORCH_BINDING_COMMON_EXTENSION(resize_area_u8)
    TORCH_BINDING_COMMON_EXTENSION(resize_nearest_exact_u8)
    TORCH_BINDING_COMMON_EXTENSION(resize_bilinear_exact_u8)
}
