#include "common.cuh"

#define TILE_W 16
#define TILE_H 16

/**
 * @brief 最大边缩放到 dst，再 padding 小边，HWC -> CHW, BGR -> RGB
 */
template<int chs>
__global__ void letter_box_kernel(uint8_t *src, float *dst, const double scale_x, const double scale_y, const int src_h,
                                  const int src_w, const int src_line_width, const int dst_h, const int dst_w,
                                  const int dst_N, const int left, const int right, const int top, const int bottom,
                                  const int temp_w, const int temp_h)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N) // 越界
        return;

    const int dst_x = idx % dst_w;
    const int dst_y = idx / dst_w;

    const int dst_idx = dst_y * dst_w + dst_x; // 对于CHW格式，基础索引

    // 检查是否在填充区域
    if (dst_x < left || dst_x >= right || dst_y < top || dst_y >= bottom)
    {
#pragma unroll
        for (int i = 0; i < chs; ++i)
        {
            dst[dst_idx + i * dst_N] = 114.0f / 255.0f; // 灰色填充值归一化
        }
        return;
    }

    // 在有效图像区域内，需要进行双线性插值
    // 计算在缩放后图像中的相对坐标
    const int temp_x = dst_x - left;
    const int temp_y = dst_y - top;

    // ========== 阶段1：水平插值（完全按OpenCV方式） ==========
    float fx = (temp_x + 0.5) * scale_x - 0.5;
    int   sx = __float2int_rd(fx);
    fx -= sx;

    // 边界处理
    if (sx < 0)
    {
        fx = 0.0f;
        sx = 0;
    }
    else if (sx >= src_w - 1)
    {
        fx = 0.0f;
        sx = src_w - 1;
    }

    int sx1 = min(sx + 1, src_w - 1);

    short alpha0 = saturate_cast<short>((1.0f - fx) * (float)INTER_RESIZE_COEF_SCALE);
    short alpha1 = INTER_RESIZE_COEF_SCALE - alpha0;

    // ========== 阶段2：垂直插值（完全按OpenCV方式） ==========
    float fyy = (temp_y + 0.5) * scale_y - 0.5;
    int   sy  = __float2int_rd(fyy);
    fyy -= sy;

    if (sy < 0)
    {
        fyy = 0.0f;
        sy  = 0;
    }
    else if (sy >= src_h - 1)
    {
        fyy = 0.0f;
        sy  = src_h - 1;
    }

    int sy1 = min(sy + 1, src_h - 1);

    short beta0 = saturate_cast<short>((1.0f - fyy) * (float)INTER_RESIZE_COEF_SCALE);
    short beta1 = INTER_RESIZE_COEF_SCALE - beta0;

    // 获取源数据指针
    uint8_t *row0 = src + sy * src_line_width;
    uint8_t *row1 = src + sy1 * src_line_width;

#pragma unroll
    for (int i = 0; i < chs; ++i)
    {
        // 水平插值（模拟HResizeLinear的行为）
        // WT t0 = S0[sx]*a0 + S0[sx + cn]*a1;
        int hval0 = row0[sx * chs + i] * alpha0 + row0[sx1 * chs + i] * alpha1;
        int hval1 = row1[sx * chs + i] * alpha0 + row1[sx1 * chs + i] * alpha1;

        // 垂直插值 - 模拟VResizeLinear<uchar>的公式
        // dst[x] = uchar(( ((b0 * (S0[x] >> 4)) >> 16) + ((b1 * (S1[x] >> 4)) >> 16) + 2)>>2);
        int term1  = (beta0 * (hval0 >> 4)) >> 16; // 第一项
        int term2  = (beta1 * (hval1 >> 4)) >> 16; // 第二项
        int result = (term1 + term2 + 2) >> 2;     // 加法、加2、右移2位

        // 使用与OpenCV完全相同的转换方式：直接uchar()转换
        // BGR到RGB转换：交换通道0和通道2
        const int channel_idx              = (chs == 3 && i < 3) ? (2 - i) : i;
        dst[dst_idx + channel_idx * dst_N] = result / 255.0f;
    }
}

template<int chs>
__global__ void letter_box_shared_kernel(const uint8_t *__restrict__ src, float *__restrict__ dst, const double scale_x,
                                         const double scale_y, const int src_h, const int src_w,
                                         const int src_line_width, const int dst_h, const int dst_w, const int dst_N,
                                         const int left, const int right, const int top, const int bottom)
{
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    const int bx0    = blockIdx.x * blockDim.x;
    const int by0    = blockIdx.y * blockDim.y;
    const int bx_end = min(bx0 + (int)blockDim.x, dst_w) - 1;
    const int by_end = min(by0 + (int)blockDim.y, dst_h) - 1;

    const int vx0 = max(bx0, left);
    const int vx1 = min(bx_end, right - 1);
    const int vy0 = max(by0, top);
    const int vy1 = min(by_end, bottom - 1);

    const bool has_valid = (vx0 <= vx1 && vy0 <= vy1);
    int        sx0 = 0, sy0 = 0, tileW = 0, tileH = 0;

    extern __shared__ uint8_t s_tile[];

    if (has_valid)
    {
        float fx_min = ((vx0 - left) + 0.5) * scale_x - 0.5;
        float fx_max = ((vx1 - left) + 0.5) * scale_x - 0.5;
        float fy_min = ((vy0 - top) + 0.5) * scale_y - 0.5;
        float fy_max = ((vy1 - top) + 0.5) * scale_y - 0.5;

        sx0            = max(0, min(src_w - 1, __float2int_rd(fx_min)));
        const int sx_hi = max(0, min(src_w - 1, __float2int_rd(fx_max) + 1));
        sy0            = max(0, min(src_h - 1, __float2int_rd(fy_min)));
        const int sy_hi = max(0, min(src_h - 1, __float2int_rd(fy_max) + 1));

        tileW = sx_hi - sx0 + 1;
        tileH = sy_hi - sy0 + 1;

        for (int ty = threadIdx.y; ty < tileH; ty += blockDim.y)
        {
            const uint8_t *src_row = src + (sy0 + ty) * src_line_width + sx0 * chs;
            uint8_t       *dst_row = s_tile + ty * tileW * chs;
            for (int tx = threadIdx.x; tx < tileW; tx += blockDim.x)
            {
#pragma unroll
                for (int i = 0; i < chs; ++i)
                {
                    dst_row[tx * chs + i] = src_row[tx * chs + i];
                }
            }
        }
    }
    __syncthreads();

    if (dst_x >= dst_w || dst_y >= dst_h)
        return;

    const int dst_idx = dst_y * dst_w + dst_x;

    if (dst_x < left || dst_x >= right || dst_y < top || dst_y >= bottom)
    {
#pragma unroll
        for (int i = 0; i < chs; ++i)
        {
            dst[dst_idx + i * dst_N] = 114.0f / 255.0f;
        }
        return;
    }

    const int temp_x = dst_x - left;
    const int temp_y = dst_y - top;

    float fx = (temp_x + 0.5) * scale_x - 0.5;
    int   sx = __float2int_rd(fx);
    fx -= sx;
    if (sx < 0)
    {
        fx = 0.0f;
        sx = 0;
    }
    else if (sx >= src_w - 1)
    {
        fx = 0.0f;
        sx = src_w - 1;
    }
    int   sx1    = min(sx + 1, src_w - 1);
    short alpha0 = saturate_cast<short>((1.0f - fx) * (float)INTER_RESIZE_COEF_SCALE);
    short alpha1 = INTER_RESIZE_COEF_SCALE - alpha0;

    float fyy = (temp_y + 0.5) * scale_y - 0.5;
    int   sy  = __float2int_rd(fyy);
    fyy -= sy;
    if (sy < 0)
    {
        fyy = 0.0f;
        sy  = 0;
    }
    else if (sy >= src_h - 1)
    {
        fyy = 0.0f;
        sy  = src_h - 1;
    }
    int   sy1   = min(sy + 1, src_h - 1);
    short beta0 = saturate_cast<short>((1.0f - fyy) * (float)INTER_RESIZE_COEF_SCALE);
    short beta1 = INTER_RESIZE_COEF_SCALE - beta0;

    const uint8_t *row0 = s_tile + (sy - sy0) * tileW * chs;
    const uint8_t *row1 = s_tile + (sy1 - sy0) * tileW * chs;
    const int      lx0  = (sx - sx0) * chs;
    const int      lx1  = (sx1 - sx0) * chs;

#pragma unroll
    for (int i = 0; i < chs; ++i)
    {
        int hval0  = row0[lx0 + i] * alpha0 + row0[lx1 + i] * alpha1;
        int hval1  = row1[lx0 + i] * alpha0 + row1[lx1 + i] * alpha1;
        int term1  = (beta0 * (hval0 >> 4)) >> 16;
        int term2  = (beta1 * (hval1 >> 4)) >> 16;
        int result = (term1 + term2 + 2) >> 2;

        const int channel_idx              = (chs == 3 && i < 3) ? (2 - i) : i;
        dst[dst_idx + channel_idx * dst_N] = result / 255.0f;
    }
}

struct LetterBoxParams
{
    int    src_height, src_width, src_ch, src_line_size, dst_N;
    int    temp_w, temp_h, left, right, top, bottom;
    double scale_x, scale_y;
};

static LetterBoxParams compute_letter_box_params(const torch::Tensor &src, const int dst_height, const int dst_width)
{
    LetterBoxParams p{};
    p.src_height    = src.size(0);
    p.src_width     = src.size(1);
    p.src_ch        = src.dim() == 2 ? 1 : src.size(2);
    p.src_line_size = p.src_width * p.src_ch;
    p.dst_N         = dst_height * dst_width;

    const double r_w   = (double)dst_width / p.src_width;
    const double r_y   = (double)dst_height / p.src_height;
    const double ratio = min(r_w, r_y);

    p.temp_w  = (int)round(p.src_width * ratio);
    p.temp_h  = (int)round(p.src_height * ratio);
    p.scale_x = (double)p.src_width / p.temp_w;
    p.scale_y = (double)p.src_height / p.temp_h;

    const int dw       = (dst_width - p.temp_w) / 2;
    const int dh       = (dst_height - p.temp_h) / 2;
    const int pad_top  = (int)round(dh - 0.1);
    const int pad_left = (int)round(dw - 0.1);

    p.top    = pad_top;
    p.bottom = pad_top + p.temp_h;
    p.left   = pad_left;
    p.right  = pad_left + p.temp_w;
    return p;
}

torch::Tensor img_letter_box(torch::Tensor src, const int dst_height, const int dst_width)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    const auto p = compute_letter_box_params(src, dst_height, dst_width);

    auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor dst     = src.dim() == 2 ? torch::zeros({dst_height, dst_width}, options)
                                           : torch::zeros({p.src_ch, dst_height, dst_width}, options);

    dim3 block(THREADS);
    dim3 grid(divUp(p.dst_N, THREADS));

    uint8_t *src_ptr = src.data_ptr<uint8_t>();
    float   *dst_ptr = dst.data_ptr<float>();

    if (p.src_ch == 1)
    {
        letter_box_kernel<1><<<grid, block>>>(src_ptr, dst_ptr, p.scale_x, p.scale_y, p.src_height, p.src_width,
                                              p.src_line_size, dst_height, dst_width, p.dst_N, p.left, p.right, p.top,
                                              p.bottom, p.temp_w, p.temp_h);
    }
    else if (p.src_ch == 3)
    {
        letter_box_kernel<3><<<grid, block>>>(src_ptr, dst_ptr, p.scale_x, p.scale_y, p.src_height, p.src_width,
                                              p.src_line_size, dst_height, dst_width, p.dst_N, p.left, p.right, p.top,
                                              p.bottom, p.temp_w, p.temp_h);
    }

    return dst;
}

torch::Tensor img_letter_box_shared(torch::Tensor src, const int dst_height, const int dst_width)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    const auto p = compute_letter_box_params(src, dst_height, dst_width);

    auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, 0);
    torch::Tensor dst     = src.dim() == 2 ? torch::zeros({dst_height, dst_width}, options)
                                           : torch::zeros({p.src_ch, dst_height, dst_width}, options);

    const uint8_t *src_ptr = src.data_ptr<uint8_t>();
    float         *dst_ptr = dst.data_ptr<float>();

    const int    max_tile_w   = (int)ceil(TILE_W * p.scale_x) + 3;
    const int    max_tile_h   = (int)ceil(TILE_H * p.scale_y) + 3;
    const size_t shared_bytes = (size_t)max_tile_w * max_tile_h * p.src_ch * sizeof(uint8_t);

    if (shared_bytes <= 48 * 1024)
    {
        dim3 block(TILE_W, TILE_H);
        dim3 grid(divUp(dst_width, TILE_W), divUp(dst_height, TILE_H));
        if (p.src_ch == 1)
        {
            letter_box_shared_kernel<1><<<grid, block, shared_bytes>>>(
                src_ptr, dst_ptr, p.scale_x, p.scale_y, p.src_height, p.src_width, p.src_line_size, dst_height,
                dst_width, p.dst_N, p.left, p.right, p.top, p.bottom);
        }
        else if (p.src_ch == 3)
        {
            letter_box_shared_kernel<3><<<grid, block, shared_bytes>>>(
                src_ptr, dst_ptr, p.scale_x, p.scale_y, p.src_height, p.src_width, p.src_line_size, dst_height,
                dst_width, p.dst_N, p.left, p.right, p.top, p.bottom);
        }
    }
    else
    {
        dim3 block(THREADS);
        dim3 grid(divUp(p.dst_N, THREADS));
        if (p.src_ch == 1)
        {
            letter_box_kernel<1><<<grid, block>>>(const_cast<uint8_t *>(src_ptr), dst_ptr, p.scale_x, p.scale_y,
                                                  p.src_height, p.src_width, p.src_line_size, dst_height, dst_width,
                                                  p.dst_N, p.left, p.right, p.top, p.bottom, p.temp_w, p.temp_h);
        }
        else if (p.src_ch == 3)
        {
            letter_box_kernel<3><<<grid, block>>>(const_cast<uint8_t *>(src_ptr), dst_ptr, p.scale_x, p.scale_y,
                                                  p.src_height, p.src_width, p.src_line_size, dst_height, dst_width,
                                                  p.dst_N, p.left, p.right, p.top, p.bottom, p.temp_w, p.temp_h);
        }
    }

    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(img_letter_box)
    TORCH_BINDING_COMMON_EXTENSION(img_letter_box_shared)
}