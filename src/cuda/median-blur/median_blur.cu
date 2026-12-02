#include "common.cuh"

template<typename T>
__device__ __forceinline__ void SWAP(T &a, T &b)
{
    T tmp = min(a, b);
    b     = max(a, b);
    a     = tmp;
}

template<typename T>
__device__ __forceinline__ T sort_network_9(T *v)
{
    SWAP(v[0], v[1]); SWAP(v[3], v[4]); SWAP(v[6], v[7]);
    SWAP(v[1], v[2]); SWAP(v[4], v[5]); SWAP(v[7], v[8]);
    SWAP(v[0], v[1]); SWAP(v[3], v[4]); SWAP(v[6], v[7]);
    SWAP(v[0], v[3]); SWAP(v[3], v[6]); SWAP(v[0], v[3]);
    SWAP(v[1], v[4]); SWAP(v[4], v[7]); SWAP(v[1], v[4]);
    SWAP(v[2], v[5]); SWAP(v[5], v[8]); SWAP(v[2], v[5]);
    SWAP(v[1], v[3]); SWAP(v[5], v[7]);
    SWAP(v[2], v[6]); SWAP(v[4], v[6]); SWAP(v[2], v[4]);
    SWAP(v[2], v[3]); SWAP(v[5], v[6]);
    SWAP(v[3], v[4]); SWAP(v[4], v[5]);
    return v[4];
}

template<typename T, int WS>
__device__ __forceinline__ T partial_sort_median(T *v)
{
    constexpr int median_idx = WS / 2;
#pragma unroll
    for (int i = 0; i <= median_idx; ++i)
    {
        int min_idx = i;
        T   min_val = v[i];
        for (int j = i + 1; j < WS; ++j)
        {
            if (v[j] < min_val)
            {
                min_val = v[j];
                min_idx = j;
            }
        }
        T tmp      = v[i];
        v[i]       = v[min_idx];
        v[min_idx] = tmp;
    }
    return v[median_idx];
}

// 小窗口中值滤波 (3x3 排序网络 / 5x5, 7x7 部分选择排序)，2D Block (32x8)
template<typename T, int CH, int RADIUS>
__global__ void median_blur_small_kernel(const T *__restrict__ src, T *__restrict__ dst, const int H, const int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H)
        return;

    constexpr int K    = 2 * RADIUS + 1;
    constexpr int WS   = K * K;
    const int     base = (y * W + x) * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        T   values[WS];
        int count = 0;
#pragma unroll
        for (int ky = -RADIUS; ky <= RADIUS; ++ky)
        {
            const int yy = border_replicate(y + ky, H);
#pragma unroll
            for (int kx = -RADIUS; kx <= RADIUS; ++kx)
            {
                const int xx    = border_replicate(x + kx, W);
                values[count++] = __ldg(&src[(yy * W + xx) * CH + c]);
            }
        }

        if constexpr (WS == 9)
        {
            dst[base + c] = sort_network_9(values);
        }
        else
        {
            dst[base + c] = partial_sort_median<T, WS>(values);
        }
    }
}

// 大窗口 uint8 中值滤波：Huang O(1) 滑动直方图 + 水平分块提高并行度，支持 CH=1 和 CH=3
template<int RADIUS, int CH, int TILE_W>
__global__ void median_blur_hist_u8_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const int H,
                                           const int W)
{
    const int x_start = blockIdx.x * TILE_W;
    const int y       = blockIdx.y * blockDim.y + threadIdx.y;
    const int c       = blockIdx.z;
    if (y >= H || x_start >= W || c >= CH)
        return;

    const int x_end = min(x_start + TILE_W, W);

    constexpr int K           = 2 * RADIUS + 1;
    constexpr int window_size = K * K;
    constexpr int mid         = (window_size + 1) / 2;

    uint16_t hist[256];
#pragma unroll
    for (int i = 0; i < 256; ++i) hist[i] = 0;

    // 初始化当前 tile 起始像素 x_start 的完整窗口直方图
    for (int dy = -RADIUS; dy <= RADIUS; ++dy)
    {
        const int      yy  = border_replicate(y + dy, H);
        const uint8_t *row = src + yy * W * CH + c;
        for (int dx = -RADIUS; dx <= RADIUS; ++dx)
        {
            const int xx = border_replicate(x_start + dx, W);
            hist[__ldg(&row[xx * CH])]++;
        }
    }

    int median_bin = 0;
    int count_le   = 0;
    while (median_bin < 255)
    {
        count_le += hist[median_bin];
        if (count_le >= mid)
            break;
        median_bin++;
    }
    dst[(y * W + x_start) * CH + c] = static_cast<uint8_t>(median_bin);

    // 水平滑动更新直方图并跟踪中值桶
    for (int x = x_start + 1; x < x_end; ++x)
    {
        const int remove_col = border_replicate(x - RADIUS - 1, W);
        const int add_col    = border_replicate(x + RADIUS, W);

        for (int dy = -RADIUS; dy <= RADIUS; ++dy)
        {
            const int      yy      = border_replicate(y + dy, H);
            const uint8_t *row     = src + yy * W * CH + c;
            const uint8_t  v_rem   = __ldg(&row[remove_col * CH]);
            const uint8_t  v_add   = __ldg(&row[add_col * CH]);
            hist[v_rem]--;
            if (v_rem <= median_bin)
                count_le--;
            hist[v_add]++;
            if (v_add <= median_bin)
                count_le++;
        }

        while (count_le < mid)
        {
            median_bin++;
            count_le += hist[median_bin];
        }
        while (count_le - static_cast<int>(hist[median_bin]) >= mid)
        {
            count_le -= hist[median_bin];
            median_bin--;
        }

        dst[(y * W + x) * CH + c] = static_cast<uint8_t>(median_bin);
    }
}

torch::Tensor median_blur(torch::Tensor src, torch::Tensor dst, const int ksz)
{
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    TORCH_CHECK(src.scalar_type() == dst.scalar_type(), "src and dst dtype must match")
    TORCH_CHECK(src.sizes() == dst.sizes(), "src and dst shape must match")

    const int H  = src.size(0);
    const int W  = src.size(1);
    const int CH = src.dim() == 2 ? 1 : src.size(2);
    TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")

    if (src.scalar_type() == torch::kFloat32)
    {
        dim3 block(32, 8);
        dim3 grid(divUp(W, 32), divUp(H, 8));
        if (ksz == 3)
        {
            if (CH == 1)
                median_blur_small_kernel<float, 1, 1><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), H, W);
            else
                median_blur_small_kernel<float, 3, 1><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), H, W);
        }
        else if (ksz == 5)
        {
            if (CH == 1)
                median_blur_small_kernel<float, 1, 2><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), H, W);
            else
                median_blur_small_kernel<float, 3, 2><<<grid, block>>>(src.data_ptr<float>(), dst.data_ptr<float>(), H, W);
        }
        else
        {
            TORCH_CHECK(false, "float32 median_blur only supports ksz 3 or 5")
        }
    }
    else if (src.scalar_type() == torch::kUInt8)
    {
        if (ksz <= 7)
        {
            dim3 block(32, 8);
            dim3 grid(divUp(W, 32), divUp(H, 8));
            if (ksz == 3)
            {
                if (CH == 1)
                    median_blur_small_kernel<uint8_t, 1, 1>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
                else
                    median_blur_small_kernel<uint8_t, 3, 1>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
            }
            else if (ksz == 5)
            {
                if (CH == 1)
                    median_blur_small_kernel<uint8_t, 1, 2>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
                else
                    median_blur_small_kernel<uint8_t, 3, 2>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
            }
            else if (ksz == 7)
            {
                if (CH == 1)
                    median_blur_small_kernel<uint8_t, 1, 3>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
                else
                    median_blur_small_kernel<uint8_t, 3, 3>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
            }
        }
        else
        {
            constexpr int TILE_W = 64;
            dim3          block(1, 32, 1);
            dim3          grid(divUp(W, TILE_W), divUp(H, 32), CH);
            if (ksz == 9)
            {
                if (CH == 1)
                    median_blur_hist_u8_kernel<4, 1, TILE_W>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
                else
                    median_blur_hist_u8_kernel<4, 3, TILE_W>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
            }
            else if (ksz == 15)
            {
                if (CH == 1)
                    median_blur_hist_u8_kernel<7, 1, TILE_W>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
                else
                    median_blur_hist_u8_kernel<7, 3, TILE_W>
                        <<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H, W);
            }
            else
            {
                TORCH_CHECK(false, "Unsupported ksz for uint8 median_blur")
            }
        }
    }
    else
    {
        TORCH_CHECK(false, "median_blur only supports float32 and uint8")
    }

    return dst;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(median_blur)
}
