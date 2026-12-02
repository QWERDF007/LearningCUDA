#include "common.cuh"

static const int hsv_shift = 12;

__device__ __forceinline__ int sdiv_table(int v)
{
    return saturate_cast<int>((255 << hsv_shift) / (1.0 * v));
}

__device__ __forceinline__ int hdiv_table180(int v)
{
    return saturate_cast<int>((180 << hsv_shift) / (6.0 * v));
}

/**
 * @brief 融合核函数：单遍完成 BGR2HSV -> inRange -> 掩码提取，消除 hsv/mask 中间显存读写
 */
__global__ void extract_color_fused_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst,
                                           const int lower_h, const int lower_s, const int lower_v, const int upper_h,
                                           const int upper_s, const int upper_v, const bool is_invert, const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;

    const int     base = tid * 3;
    const uint8_t b    = src[base];
    const uint8_t g    = src[base + 1];
    const uint8_t r    = src[base + 2];

    const int     v    = max(b, max(g, r));
    const int     vmin = min(b, min(g, r));
    const uint8_t diff = saturate_cast<uint8_t>(v - vmin);

    const int vr = (v == r) ? -1 : 0;
    const int vg = (v == g) ? -1 : 0;

    const int s = (diff * sdiv_table(v) + (1 << (hsv_shift - 1))) >> hsv_shift;
    int       h = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));
    h           = (h * hdiv_table180(diff) + (1 << (hsv_shift - 1))) >> hsv_shift;
    h += (h >> 31) & 180;
    const uint8_t h_u8 = saturate_cast<uint8_t>(h);

    bool cond = (h_u8 >= lower_h && h_u8 <= upper_h) && (s >= lower_s && s <= upper_s) && (v >= lower_v && v <= upper_v);
    if (is_invert)
        cond = !cond;

    dst[base]     = cond ? b : 0;
    dst[base + 1] = cond ? g : 0;
    dst[base + 2] = cond ? r : 0;
}

void extract_color_uint8_t(torch::Tensor src, torch::Tensor dst, torch::Tensor hsv, torch::Tensor mask, const int lower,
                           const int upper, const bool is_invert)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_SAME_SIZE(src, dst)

    const int H = src.size(0);
    const int W = src.size(1);
    const int N = H * W;

    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS));
    extract_color_fused_kernel<<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), lower, 43, 46, upper,
                                                255, 255, is_invert, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(extract_color_uint8_t)
}
