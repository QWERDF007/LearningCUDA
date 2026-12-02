#include "common.cuh"

enum class AdaptiveBinaryType
{
    BINARY     = 0,
    BINARY_INV = 1
};

// ---------------- 1. Mean (Separable Box Filter + Threshold) ----------------

template<int CH>
__global__ void box_sep_h_kernel(const uint8_t *__restrict__ src, int32_t *__restrict__ tmp, const int ks_w,
                                 const int H, const int W, const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    const int x      = idx % W;
    const int y      = idx / W;
    const int half_w = ks_w / 2;
    const int base   = idx * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        int32_t sum = 0;
        for (int kx = -half_w; kx <= half_w; ++kx)
        {
            const int xx = border_replicate(x + kx, W);
            sum += src[(y * W + xx) * CH + c];
        }
        tmp[base + c] = sum;
    }
}

template<AdaptiveBinaryType Mode, int CH>
__global__ void box_sep_v_thresh_kernel(const uint8_t *__restrict__ src, const int32_t *__restrict__ tmp,
                                        uint8_t *__restrict__ dst, const int ks_h, const int ks_w, const int H,
                                        const int W, const int N, const uint8_t maxval, const int idelta)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    const int    x      = idx % W;
    const int    y      = idx / W;
    const int    half_h = ks_h / 2;
    const double area   = static_cast<double>(ks_h * ks_w);
    const int    base   = idx * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        int32_t sum = 0;
        for (int ky = -half_h; ky <= half_h; ++ky)
        {
            const int yy = border_replicate(y + ky, H);
            sum += tmp[(yy * W + x) * CH + c];
        }
        const int mean_u8 = saturate_cast<uint8_t>(static_cast<double>(sum) / area);
        const int s       = src[base + c];
        if constexpr (Mode == AdaptiveBinaryType::BINARY)
            dst[base + c] = (s > mean_u8 - idelta) ? maxval : 0;
        else
            dst[base + c] = (s > mean_u8 - idelta) ? 0 : maxval;
    }
}

// ---------------- 2. Gaussian (Separable Gaussian + Threshold) ----------------

template<int CH>
__global__ void gauss_sep_h_kernel(const uint8_t *__restrict__ src, float *__restrict__ tmp,
                                   const float *__restrict__ weights, const int ks_w, const int H, const int W,
                                   const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    const int x      = idx % W;
    const int y      = idx / W;
    const int half_w = ks_w / 2;
    const int base   = idx * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        float sum = 0.0f;
        for (int kx = -half_w; kx <= half_w; ++kx)
        {
            const int xx = border_replicate(x + kx, W);
            sum += weights[kx + half_w] * src[(y * W + xx) * CH + c];
        }
        tmp[base + c] = sum;
    }
}

template<AdaptiveBinaryType Mode, int CH>
__global__ void gauss_sep_v_thresh_kernel(const uint8_t *__restrict__ src, const float *__restrict__ tmp,
                                          uint8_t *__restrict__ dst, const float *__restrict__ weights, const int ks_h,
                                          const int H, const int W, const int N, const uint8_t maxval, const int idelta)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    const int x      = idx % W;
    const int y      = idx / W;
    const int half_h = ks_h / 2;
    const int base   = idx * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        float sum = 0.0f;
        for (int ky = -half_h; ky <= half_h; ++ky)
        {
            const int yy = border_replicate(y + ky, H);
            sum += weights[ky + half_h] * tmp[(yy * W + x) * CH + c];
        }
        const int mean_u8 = saturate_cast<uint8_t>(sum);
        const int s       = src[base + c];
        if constexpr (Mode == AdaptiveBinaryType::BINARY)
            dst[base + c] = (s > mean_u8 - idelta) ? maxval : 0;
        else
            dst[base + c] = (s > mean_u8 - idelta) ? 0 : maxval;
    }
}

// ---------------- 3. Percentage (Separable Unpadded Box Sum + Threshold) ----------------

template<int CH>
__global__ void pct_sep_h_kernel(const uint8_t *__restrict__ src, int32_t *__restrict__ tmp, const int ks_w,
                                 const int H, const int W, const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    const int x      = idx % W;
    const int y      = idx / W;
    const int half_w = ks_w / 2;
    const int x1     = max(x - half_w, 0);
    const int x2     = min(x + half_w, W - 1);
    const int base   = idx * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        int32_t sum = 0;
        for (int xx = x1; xx <= x2; ++xx)
        {
            sum += src[(y * W + xx) * CH + c];
        }
        tmp[base + c] = sum;
    }
}

template<AdaptiveBinaryType Mode, int CH>
__global__ void pct_sep_v_thresh_kernel(const uint8_t *__restrict__ src, const int32_t *__restrict__ tmp,
                                        uint8_t *__restrict__ dst, const int ks_h, const int ks_w, const int H,
                                        const int W, const int N, const uint8_t maxval, const double percentage)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;

    const int x      = idx % W;
    const int y      = idx / W;
    const int half_h = ks_h / 2;
    const int half_w = ks_w / 2;

    const int y1    = max(y - half_h, 0);
    const int y2    = min(y + half_h, H - 1);
    const int x1    = max(x - half_w, 0);
    const int x2    = min(x + half_w, W - 1);
    const int count = (x2 - x1 + 1) * (y2 - y1 + 1);
    const int base  = idx * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        int32_t sum = 0;
        for (int yy = y1; yy <= y2; ++yy)
        {
            sum += tmp[(yy * W + x) * CH + c];
        }
        const bool cond = (src[base + c] * count < sum * percentage);
        if constexpr (Mode == AdaptiveBinaryType::BINARY)
            dst[base + c] = cond ? 0 : maxval;
        else
            dst[base + c] = cond ? maxval : 0;
    }
}

// ---------------- Host Dispatchers ----------------

void adaptive_threshold_mean(torch::Tensor src, torch::Tensor tmp_i32, torch::Tensor dst, const double maxval,
                             const int ksz, const double delta, const bool is_inv)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp_i32, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp_i32)
    CHECK_TORCH_TENSOR_DEVICE(dst)

    const int     H      = src.size(0);
    const int     W      = src.size(1);
    const int     CH     = src.dim() == 2 ? 1 : src.size(2);
    const int     N      = H * W;
    const int     idelta = is_inv ? static_cast<int>(floor(delta)) : static_cast<int>(ceil(delta));
    const int     imax   = static_cast<int>(lrint(maxval));
    const uint8_t mv     = static_cast<uint8_t>(imax < 0 ? 0 : (imax > 255 ? 255 : imax));

    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS));

    if (CH == 1)
    {
        box_sep_h_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), ksz, H, W, N);
        if (is_inv)
            box_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY_INV, 1><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                idelta);
        else
            box_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY, 1><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                idelta);
    }
    else
    {
        box_sep_h_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), ksz, H, W, N);
        if (is_inv)
            box_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY_INV, 3><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                idelta);
        else
            box_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY, 3><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                idelta);
    }
}

void adaptive_threshold_gaussian(torch::Tensor src, torch::Tensor tmp_f32, torch::Tensor dst, torch::Tensor weights_1d,
                                 const double maxval, const int ksz, const double delta, const bool is_inv)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp_f32, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(weights_1d, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp_f32)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(weights_1d)

    const int     H      = src.size(0);
    const int     W      = src.size(1);
    const int     CH     = src.dim() == 2 ? 1 : src.size(2);
    const int     N      = H * W;
    const int     idelta = is_inv ? static_cast<int>(floor(delta)) : static_cast<int>(ceil(delta));
    const int     imax   = static_cast<int>(lrint(maxval));
    const uint8_t mv     = static_cast<uint8_t>(imax < 0 ? 0 : (imax > 255 ? 255 : imax));

    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS));

    if (CH == 1)
    {
        gauss_sep_h_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_f32.data_ptr<float>(),
                                               weights_1d.data_ptr<float>(), ksz, H, W, N);
        if (is_inv)
            gauss_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY_INV, 1><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_f32.data_ptr<float>(), dst.data_ptr<uint8_t>(),
                weights_1d.data_ptr<float>(), ksz, H, W, N, mv, idelta);
        else
            gauss_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY, 1><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_f32.data_ptr<float>(), dst.data_ptr<uint8_t>(),
                weights_1d.data_ptr<float>(), ksz, H, W, N, mv, idelta);
    }
    else
    {
        gauss_sep_h_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_f32.data_ptr<float>(),
                                               weights_1d.data_ptr<float>(), ksz, H, W, N);
        if (is_inv)
            gauss_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY_INV, 3><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_f32.data_ptr<float>(), dst.data_ptr<uint8_t>(),
                weights_1d.data_ptr<float>(), ksz, H, W, N, mv, idelta);
        else
            gauss_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY, 3><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_f32.data_ptr<float>(), dst.data_ptr<uint8_t>(),
                weights_1d.data_ptr<float>(), ksz, H, W, N, mv, idelta);
    }
}

void adaptive_threshold_percentage(torch::Tensor src, torch::Tensor tmp_i32, torch::Tensor dst, const double maxval,
                                   const int ksz, const double percentage, const bool is_inv)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp_i32, torch::kInt32)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(tmp_i32)
    CHECK_TORCH_TENSOR_DEVICE(dst)

    const int     H  = src.size(0);
    const int     W  = src.size(1);
    const int     CH = src.dim() == 2 ? 1 : src.size(2);
    const int     N      = H * W;
    const int     imax   = static_cast<int>(lrint(maxval));
    const uint8_t mv     = static_cast<uint8_t>(imax < 0 ? 0 : (imax > 255 ? 255 : imax));

    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS));

    if (CH == 1)
    {
        pct_sep_h_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), ksz, H, W, N);
        if (is_inv)
            pct_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY_INV, 1><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                percentage);
        else
            pct_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY, 1><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                percentage);
    }
    else
    {
        pct_sep_h_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), ksz, H, W, N);
        if (is_inv)
            pct_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY_INV, 3><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                percentage);
        else
            pct_sep_v_thresh_kernel<AdaptiveBinaryType::BINARY, 3><<<grid, block>>>(
                src.data_ptr<uint8_t>(), tmp_i32.data_ptr<int32_t>(), dst.data_ptr<uint8_t>(), ksz, ksz, H, W, N, mv,
                percentage);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(adaptive_threshold_mean)
    TORCH_BINDING_COMMON_EXTENSION(adaptive_threshold_gaussian)
    TORCH_BINDING_COMMON_EXTENSION(adaptive_threshold_percentage)
}
