#include "common.cuh"

#define WARP_SIZE 32

template<typename CT>
__device__ __forceinline__ CT warp_inclusive_scan(CT val, const int lane)
{
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1)
    {
        const CT n = __shfl_up_sync(0xffffffff, val, offset);
        if (lane >= offset)
            val += n;
    }
    return val;
}

/**
 * @brief 行方向并行前缀和核函数：每行由 1 个 block(256线程) 分块执行 warp-scan + 块内归约
 */
template<typename T, typename CT, typename OutT, int CH>
__global__ void integral_row_scan_kernel(const T *__restrict__ src, OutT *__restrict__ buf, const int src_h,
                                         const int src_w, const int dst_w)
{
    const int y = blockIdx.x;
    if (y >= src_h)
        return;

    const int tid      = threadIdx.x;
    const int lane     = tid & (WARP_SIZE - 1);
    const int warp_id  = tid >> 5;
    constexpr int num_warps = THREADS / WARP_SIZE;

    __shared__ CT warp_totals[num_warps];

    const T *in_row  = src + y * src_w * CH;
    OutT    *out_row = buf + (y + 1) * dst_w * CH;

    if (tid < CH)
    {
        out_row[tid] = static_cast<OutT>(0);
    }

    CT carry[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        carry[c] = 0;
    }

    for (int x0 = 0; x0 < src_w; x0 += THREADS)
    {
        const int x     = x0 + tid;
        const bool valid = (x < src_w);

#pragma unroll
        for (int c = 0; c < CH; ++c)
        {
            CT val = valid ? static_cast<CT>(in_row[x * CH + c]) : static_cast<CT>(0);
            val    = warp_inclusive_scan(val, lane);
            if (lane == WARP_SIZE - 1)
            {
                warp_totals[warp_id] = val;
            }
            __syncthreads();

            if (warp_id == 0)
            {
                CT wt = (tid < num_warps) ? warp_totals[tid] : static_cast<CT>(0);
                wt    = warp_inclusive_scan(wt, lane);
                if (tid < num_warps)
                    warp_totals[tid] = wt;
            }
            __syncthreads();

            const CT warp_offset = (warp_id > 0) ? warp_totals[warp_id - 1] : static_cast<CT>(0);
            const CT res         = carry[c] + warp_offset + val;
            if (valid)
            {
                out_row[(x + 1) * CH + c] = static_cast<OutT>(res);
            }
            __syncthreads();

            carry[c] += warp_totals[num_warps - 1];
            __syncthreads();
        }
    }
}

/**
 * @brief 列方向高合并度并行前缀和核函数：block(32, 8) 每次合并处理 32 个连续列元素 x 8 行
 */
template<typename DataT, typename AccT>
__global__ void integral_col_scan_kernel(DataT *__restrict__ buf, const int src_h, const int total_cols)
{
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ty  = threadIdx.y;
    const bool valid_col = (col < total_cols);

    __shared__ AccT tile[8][32];

    AccT running = 0;
    for (int y0 = 1; y0 <= src_h; y0 += 8)
    {
        const int y = y0 + ty;
        tile[ty][threadIdx.x] =
            (valid_col && y <= src_h) ? static_cast<AccT>(buf[y * total_cols + col]) : static_cast<AccT>(0);
        __syncthreads();

        // 8 行块内并行前缀和（3 步）
#pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1)
        {
            const AccT add_val = (ty >= offset) ? tile[ty - offset][threadIdx.x] : static_cast<AccT>(0);
            __syncthreads();
            tile[ty][threadIdx.x] += add_val;
            __syncthreads();
        }

        if (valid_col && y <= src_h)
        {
            buf[y * total_cols + col] = static_cast<DataT>(running + tile[ty][threadIdx.x]);
        }
        running += tile[7][threadIdx.x];
        __syncthreads();
    }
}

void integral_u8(torch::Tensor src, torch::Tensor dst)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8);
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt32);
    CHECK_TORCH_TENSOR_DEVICE(src);
    CHECK_TORCH_TENSOR_DEVICE(dst);

    const int ndim  = src.dim();
    const int src_h = src.size(0);
    const int src_w = src.size(1);
    const int dst_w = dst.size(1);
    const int ch    = (ndim == 2) ? 1 : src.size(2);

    cudaMemset(dst.data_ptr<uint32_t>(), 0, dst_w * ch * sizeof(uint32_t));

    if (ch == 1)
    {
        integral_row_scan_kernel<uint8_t, uint32_t, uint32_t, 1>
            <<<src_h, THREADS>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint32_t>(), src_h, src_w, dst_w);
    }
    else
    {
        integral_row_scan_kernel<uint8_t, uint32_t, uint32_t, 3>
            <<<src_h, THREADS>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint32_t>(), src_h, src_w, dst_w);
    }

    const int total_cols = dst_w * ch;
    dim3      col_block(32, 8);
    dim3      col_grid(divUp(total_cols, 32));
    integral_col_scan_kernel<uint32_t, uint32_t><<<col_grid, col_block>>>(dst.data_ptr<uint32_t>(), src_h, total_cols);
}

void integral_f32(torch::Tensor src, torch::Tensor dst)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kFloat32);
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kFloat32);
    CHECK_TORCH_TENSOR_DEVICE(src);
    CHECK_TORCH_TENSOR_DEVICE(dst);

    const int ndim  = src.dim();
    const int src_h = src.size(0);
    const int src_w = src.size(1);
    const int dst_w = dst.size(1);
    const int ch    = (ndim == 2) ? 1 : src.size(2);

    // 使用 double 中间缓冲做行/列累加，消除 float32 长序列前缀和误差
    auto          f64_opts = torch::TensorOptions().dtype(torch::kFloat64).device(dst.device());
    torch::Tensor buf_f64  = torch::empty(dst.sizes(), f64_opts);
    cudaMemset(buf_f64.data_ptr<double>(), 0, dst_w * ch * sizeof(double));

    if (ch == 1)
    {
        integral_row_scan_kernel<float, double, double, 1>
            <<<src_h, THREADS>>>(src.data_ptr<float>(), buf_f64.data_ptr<double>(), src_h, src_w, dst_w);
    }
    else
    {
        integral_row_scan_kernel<float, double, double, 3>
            <<<src_h, THREADS>>>(src.data_ptr<float>(), buf_f64.data_ptr<double>(), src_h, src_w, dst_w);
    }

    const int total_cols = dst_w * ch;
    dim3      col_block(32, 8);
    dim3      col_grid(divUp(total_cols, 32));
    integral_col_scan_kernel<double, double><<<col_grid, col_block>>>(buf_f64.data_ptr<double>(), src_h, total_cols);

    dst.copy_(buf_f64.to(torch::kFloat32));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(integral_u8);
    TORCH_BINDING_COMMON_EXTENSION(integral_f32);
}
