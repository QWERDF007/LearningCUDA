#include "common.cuh"

// 融合 Sobel X/Y + 梯度幅值计算：单次读取源图像并同时计算 dx、dy 与 mag (L1/L2)，
// 使用 2D Block (32x8) 消除 1D 除法取模运算。
__global__ void sobel_mag_kernel(const uint8_t *__restrict__ src, int16_t *__restrict__ dx_out,
                                 int16_t *__restrict__ dy_out, int32_t *__restrict__ mag_out,
                                 const int8_t *__restrict__ kernelx, const int8_t *__restrict__ kernely,
                                 const int apertureSize, const int H, const int W, const bool L2)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    const int half = apertureSize / 2;
    int32_t   sx   = 0;
    int32_t   sy   = 0;

    if (x >= half && x < W - half && y >= half && y < H - half)
    {
        for (int ky = -half; ky <= half; ++ky)
        {
            const int yy   = y + ky;
            const int krow = (ky + half) * apertureSize + half;
            for (int kx = -half; kx <= half; ++kx)
            {
                const int32_t pix = static_cast<int32_t>(__ldg(&src[yy * W + x + kx]));
                sx += pix * static_cast<int32_t>(__ldg(&kernelx[krow + kx]));
                sy += pix * static_cast<int32_t>(__ldg(&kernely[krow + kx]));
            }
        }
    }
    else
    {
        for (int ky = -half; ky <= half; ++ky)
        {
            const int yy   = border_reflect_101_no_branch(y + ky, H);
            const int krow = (ky + half) * apertureSize + half;
            for (int kx = -half; kx <= half; ++kx)
            {
                const int     xx  = border_reflect_101_no_branch(x + kx, W);
                const int32_t pix = static_cast<int32_t>(__ldg(&src[yy * W + xx]));
                sx += pix * static_cast<int32_t>(__ldg(&kernelx[krow + kx]));
                sy += pix * static_cast<int32_t>(__ldg(&kernely[krow + kx]));
            }
        }
    }

    const int16_t gx  = saturate_cast<int16_t>(sx);
    const int16_t gy  = saturate_cast<int16_t>(sy);
    const int     idx = y * W + x;
    dx_out[idx]       = gx;
    dy_out[idx]       = gy;
    const int32_t gx32 = static_cast<int32_t>(gx);
    const int32_t gy32 = static_cast<int32_t>(gy);
    mag_out[idx]       = L2 ? (gx32 * gx32 + gy32 * gy32) : (abs(gx32) + abs(gy32));
}

static constexpr int TG22 = 13573;

// 非极大值抑制 + 双阈值分类 (0=非边缘, 1=弱边缘, 2=强边缘)
__global__ void nms_threshold_kernel(const int16_t *__restrict__ dx, const int16_t *__restrict__ dy,
                                     const int32_t *__restrict__ mag, uint8_t *__restrict__ map, const int width,
                                     const int height, const int low, const int high)
{
    const int tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx >= width || ty >= height)
        return;

    const int idx = ty * width + tx;
    if (tx == 0 || tx == width - 1 || ty == 0 || ty == height - 1)
    {
        map[idx] = 0;
        return;
    }

    const int32_t m = __ldg(&mag[idx]);
    if (m <= low)
    {
        map[idx] = 0;
        return;
    }

    const int16_t xs    = __ldg(&dx[idx]);
    const int16_t ys    = __ldg(&dy[idx]);
    const int     x     = abs(static_cast<int>(xs));
    const int     y     = abs(static_cast<int>(ys)) << 15;
    const int     tg22x = x * TG22;

    bool isMax = false;
    if (y < tg22x)
    {
        isMax = (m > __ldg(&mag[idx - 1]) && m >= __ldg(&mag[idx + 1]));
    }
    else
    {
        const int tg67x = tg22x + (x << 16);
        if (y > tg67x)
        {
            isMax = (m > __ldg(&mag[idx - width]) && m >= __ldg(&mag[idx + width]));
        }
        else
        {
            const int s = (xs ^ ys) < 0 ? -1 : 1;
            isMax       = (m > __ldg(&mag[idx - width - s]) && m > __ldg(&mag[idx + width + s]));
        }
    }

    map[idx] = isMax ? (m > high ? 2 : 1) : 0;
}

// 共享内存块内迟滞连接：在 32x16 块内本地传播强边缘，大幅减少全局同步轮次
__global__ void hysteresis_shared_kernel(uint8_t *__restrict__ map, int32_t *__restrict__ d_changed, const int width,
                                         const int height)
{
    constexpr int BW = 32;
    constexpr int BH = 16;
    __shared__ uint8_t s_map[BH + 2][BW + 2];
    __shared__ int     s_local_changed;
    __shared__ int     s_tile_dirty;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * BW + tx;
    const int gy = blockIdx.y * BH + ty;

    if (tx == 0 && ty == 0)
        s_tile_dirty = 0;

    // 加载中心像素 + 1 像素光环
    const int lx = tx + 1;
    const int ly = ty + 1;

    uint8_t center = 0;
    if (gx < width && gy < height)
        center = map[gy * width + gx];
    s_map[ly][lx] = center;

    if (tx == 0)
        s_map[ly][0] = (gx > 0 && gy < height) ? map[gy * width + (gx - 1)] : 0;
    if (tx == BW - 1)
        s_map[ly][BW + 1] = (gx + 1 < width && gy < height) ? map[gy * width + (gx + 1)] : 0;
    if (ty == 0)
        s_map[0][lx] = (gy > 0 && gx < width) ? map[(gy - 1) * width + gx] : 0;
    if (ty == BH - 1)
        s_map[BH + 1][lx] = (gy + 1 < height && gx < width) ? map[(gy + 1) * width + gx] : 0;

    if (tx == 0 && ty == 0)
        s_map[0][0] = (gx > 0 && gy > 0) ? map[(gy - 1) * width + (gx - 1)] : 0;
    if (tx == BW - 1 && ty == 0)
        s_map[0][BW + 1] = (gx + 1 < width && gy > 0) ? map[(gy - 1) * width + (gx + 1)] : 0;
    if (tx == 0 && ty == BH - 1)
        s_map[BH + 1][0] = (gx > 0 && gy + 1 < height) ? map[(gy + 1) * width + (gx - 1)] : 0;
    if (tx == BW - 1 && ty == BH - 1)
        s_map[BH + 1][BW + 1] = (gx + 1 < width && gy + 1 < height) ? map[(gy + 1) * width + (gx + 1)] : 0;

    __syncthreads();

    const bool inside = (gx > 0 && gx < width - 1 && gy > 0 && gy < height - 1);

    // 块内迭代传播直至稳定
    while (true)
    {
        if (tx == 0 && ty == 0)
            s_local_changed = 0;
        __syncthreads();

        if (inside && s_map[ly][lx] == 1)
        {
            if (s_map[ly - 1][lx - 1] == 2 || s_map[ly - 1][lx] == 2 || s_map[ly - 1][lx + 1] == 2 ||
                s_map[ly][lx - 1] == 2 || s_map[ly][lx + 1] == 2 || s_map[ly + 1][lx - 1] == 2 ||
                s_map[ly + 1][lx] == 2 || s_map[ly + 1][lx + 1] == 2)
            {
                s_map[ly][lx]   = 2;
                s_local_changed = 1;
                s_tile_dirty    = 1;
            }
        }
        __syncthreads();

        if (s_local_changed == 0)
            break;
    }

    if (s_tile_dirty && inside && center == 1 && s_map[ly][lx] == 2)
    {
        map[gy * width + gx] = 2;
        if (tx == 0 || tx == BW - 1 || ty == 0 || ty == BH - 1)
        {
            atomicExch(d_changed, 1);
        }
    }
}

__global__ void final_kernel(const uint8_t *__restrict__ map, uint8_t *__restrict__ dst, const int N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N)
        return;
    dst[idx] = (map[idx] == 2) ? 255 : 0;
}

void cudaCanny(torch::Tensor src, torch::Tensor dst, torch::Tensor kernelx, torch::Tensor kernely, double low_thresh,
               double high_thresh, int apertureSize, bool L2gradient)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)

    const int H = src.size(0);
    const int W = src.size(1);
    const int N = H * W;

    auto opt_i32 = torch::TensorOptions().dtype(torch::kInt32).device(src.device());
    auto opt_i16 = torch::TensorOptions().dtype(torch::kInt16).device(src.device());
    auto opt_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(src.device());

    torch::Tensor d_mag     = torch::empty({N}, opt_i32);
    torch::Tensor d_map     = torch::empty({N}, opt_u8);
    torch::Tensor dx        = torch::empty({N}, opt_i16);
    torch::Tensor dy        = torch::empty({N}, opt_i16);
    torch::Tensor d_changed = torch::empty({1}, opt_i32);

    if (L2gradient)
    {
        low_thresh  = std::min(32767.0, low_thresh);
        high_thresh = std::min(32767.0, high_thresh);
        if (low_thresh > 0)
            low_thresh *= low_thresh;
        if (high_thresh > 0)
            high_thresh *= high_thresh;
    }

    const int low  = static_cast<int>(std::floor(low_thresh));
    const int high = static_cast<int>(std::floor(high_thresh));

    dim3 block32x8(32, 8);
    dim3 grid32x8(divUp(W, 32), divUp(H, 8));

    sobel_mag_kernel<<<grid32x8, block32x8>>>(
        src.data_ptr<uint8_t>(), dx.data_ptr<int16_t>(), dy.data_ptr<int16_t>(), d_mag.data_ptr<int32_t>(),
        kernelx.data_ptr<int8_t>(), kernely.data_ptr<int8_t>(), apertureSize, H, W, L2gradient);

    nms_threshold_kernel<<<grid32x8, block32x8>>>(
        dx.data_ptr<int16_t>(), dy.data_ptr<int16_t>(), d_mag.data_ptr<int32_t>(), d_map.data_ptr<uint8_t>(), W, H,
        low, high);

    dim3 block_hyst(32, 16);
    dim3 grid_hyst(divUp(W, 32), divUp(H, 16));
    int32_t *d_chg_ptr = d_changed.data_ptr<int32_t>();

    int changed = 1;
    while (changed)
    {
        cudaMemset(d_chg_ptr, 0, sizeof(int32_t));
        hysteresis_shared_kernel<<<grid_hyst, block_hyst>>>(d_map.data_ptr<uint8_t>(), d_chg_ptr, W, H);
        cudaMemcpy(&changed, d_chg_ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }

    dim3 block1d(THREADS);
    dim3 grid1d(divUp(N, THREADS));
    final_kernel<<<grid1d, block1d>>>(d_map.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(cudaCanny)
}
