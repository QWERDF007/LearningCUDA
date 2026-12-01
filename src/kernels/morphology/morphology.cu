#include "common.cuh"

// 形态学算子统一最优实现：
// 1. Erode / Dilate / Open / Close / Tophat / Blackhat / Gradient 均采用可分离 1D 共享内存 + uchar4 向量化 (SEP_VEC4_CW_T)
// 2. Open / Close / Tophat / Blackhat 通过在转置域直接衔接二阶段水平算子，将转置次数从 4 次减至 2 次
// 3. 差值运算 (Tophat / Blackhat / Gradient) 使用 128-bit uint4 + __vsubus4 指令一次处理 16 字节

template<typename _Tp>
struct MinOp
{
    static __device__ __forceinline__ _Tp init()
    {
        return std::numeric_limits<_Tp>::max();
    }

    static __device__ __forceinline__ _Tp reduce(const _Tp a, const _Tp b)
    {
        return a < b ? a : b;
    }
};

template<typename _Tp>
struct MaxOp
{
    static __device__ __forceinline__ _Tp init()
    {
        return std::numeric_limits<_Tp>::min();
    }

    static __device__ __forceinline__ _Tp reduce(const _Tp a, const _Tp b)
    {
        return a > b ? a : b;
    }
};

template<typename T, class Op>
__global__ void morphology_h_shared_vec4_u8_kernel(const T *__restrict__ tmp, T *__restrict__ dst, const int ksw,
                                                   const int H, const int W)
{
    extern __shared__ T sdata[];

    const int tx                = threadIdx.x;
    const int bx                = blockIdx.x;
    const int by                = blockIdx.y;
    constexpr int vec_size      = 4;
    const int anchor_x          = ksw / 2;
    const int block_pixel_start = bx * blockDim.x * vec_size;
    if (by >= H)
        return;

    const int global_base = by * W;
    const int block_len   = blockDim.x * vec_size;
    const int valid_len   = max(0, min(W - block_pixel_start, block_len));
    const int halo_left   = anchor_x;
    const int total_len   = valid_len + 2 * anchor_x;
    const int total_vec   = (total_len + vec_size - 1) / vec_size;
    const uchar4 neutral4 = make_uchar4(Op::init(), Op::init(), Op::init(), Op::init());

    for (int vi = tx; vi < total_vec; vi += blockDim.x)
    {
        const int gx = block_pixel_start + vi * vec_size - halo_left;
        uchar4    v;
        if (gx + 3 < 0 || gx >= W)
        {
            v = neutral4;
        }
        else
        {
            T tmpv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int xx = gx + j;
                tmpv[j]      = (xx < 0 || xx >= W) ? Op::init() : __ldg(&tmp[global_base + xx]);
            }
            v = make_uchar4(tmpv[0], tmpv[1], tmpv[2], tmpv[3]);
        }
        reinterpret_cast<uchar4 *>(sdata)[vi] = v;
    }

    __syncthreads();

    const int thread_pixel_offset = tx * vec_size;
    if (thread_pixel_offset >= valid_len)
        return;

    T         acc0 = Op::init(), acc1 = Op::init(), acc2 = Op::init(), acc3 = Op::init();
    const int sbase = halo_left + thread_pixel_offset;

    for (int kx = 0; kx < ksw; ++kx)
    {
        const int offset = kx - anchor_x;
        acc0             = Op::reduce(acc0, sdata[sbase + 0 + offset]);
        acc1             = Op::reduce(acc1, sdata[sbase + 1 + offset]);
        acc2             = Op::reduce(acc2, sdata[sbase + 2 + offset]);
        acc3             = Op::reduce(acc3, sdata[sbase + 3 + offset]);
    }

    const int out_x                                               = block_pixel_start + thread_pixel_offset;
    reinterpret_cast<uchar4 *>(dst + global_base)[out_x / 4] = make_uchar4(acc0, acc1, acc2, acc3);
}

__global__ void mat_transpose_u8x16_coalesced_write_2d_kernel(const uint8_t *__restrict__ A, uint8_t *__restrict__ B,
                                                              const int H, const int W)
{
    const int x  = blockIdx.x * blockDim.x + threadIdx.x;
    const int ay = (blockIdx.y * blockDim.y + threadIdx.y) * 16;
    if (x >= W || ay + 15 >= H)
        return;

    uint8_t pack[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        pack[i] = __ldg(&A[(ay + i) * W + x]);
    }
    reinterpret_cast<uint4 *>(B)[x * (H / 16) + (ay / 16)] = *reinterpret_cast<uint4 *>(pack);
}

__global__ void elementwise_sub_u8x16_kernel(const uint8_t *__restrict__ a, const uint8_t *__restrict__ b,
                                             uint8_t *__restrict__ c, const int N)
{
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (idx + 15 < N)
    {
        const uint4 va = *reinterpret_cast<const uint4 *>(a + idx);
        const uint4 vb = *reinterpret_cast<const uint4 *>(b + idx);
        uint4       vc;
        vc.x = __vsubus4(va.x, vb.x);
        vc.y = __vsubus4(va.y, vb.y);
        vc.z = __vsubus4(va.z, vb.z);
        vc.w = __vsubus4(va.w, vb.w);
        *reinterpret_cast<uint4 *>(c + idx) = vc;
    }
    else
    {
        for (int i = idx; i < min(idx + 16, N); ++i)
        {
            const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
            c[i]        = static_cast<uint8_t>(d > 0 ? d : 0);
        }
    }
}

template<int CH>
__global__ void hitmiss_kernel(const uint8_t *__restrict__ src, uint8_t *__restrict__ dst, const int8_t *__restrict__ SE,
                               const int ksh, const int ksw, const int H, const int W, const int N)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N)
        return;
    const int x        = tid % W;
    const int y        = tid / W;
    const int anchor_y = ksh / 2;
    const int anchor_x = ksw / 2;
    const int base     = (y * W + x) * CH;

#pragma unroll
    for (int c = 0; c < CH; ++c)
    {
        uint8_t e1     = 255;
        uint8_t e2     = 255;
        bool    has_k1 = false;
        bool    has_k2 = false;

        for (int ky = 0; ky < ksh; ++ky)
        {
            const int sy = y + ky - anchor_y;
            if (sy < 0 || sy >= H)
                continue;
            for (int kx = 0; kx < ksw; ++kx)
            {
                const int8_t se_val = __ldg(&SE[ky * ksw + kx]);
                if (se_val == 0)
                    continue;
                const int sx = x + kx - anchor_x;
                if (sx < 0 || sx >= W)
                    continue;
                const uint8_t val = __ldg(&src[(sy * W + sx) * CH + c]);
                if (se_val == 1)
                {
                    has_k1 = true;
                    e1     = MinOp<uint8_t>::reduce(e1, val);
                }
                else if (se_val == -1)
                {
                    has_k2 = true;
                    e2     = MinOp<uint8_t>::reduce(e2, static_cast<uint8_t>(~val));
                }
            }
        }

        if (!has_k1)
            e1 = 255;
        if (!has_k2)
            e2 = 255;
        dst[base + c] = e1 & e2;
    }
}

namespace
{
constexpr int MORPH_PACK = 4;

inline void launch_transpose(const uint8_t *in, uint8_t *out, const int rows, const int cols)
{
    dim3 tblock(32, 1);
    dim3 tgrid(divUp(cols, tblock.x), divUp(rows, 16));
    mat_transpose_u8x16_coalesced_write_2d_kernel<<<tgrid, tblock>>>(in, out, rows, cols);
}

template<class Op>
inline void launch_h_pass(const uint8_t *in, uint8_t *out, const int rows, const int cols, const int ksize)
{
    dim3         block(THREADS);
    dim3         grid(divUp(cols, THREADS * MORPH_PACK), rows);
    const size_t smem_size = (THREADS * MORPH_PACK + ksize - 1) * sizeof(uint8_t);
    morphology_h_shared_vec4_u8_kernel<uint8_t, Op><<<grid, block, smem_size>>>(in, out, ksize, rows, cols);
}

template<class Op>
inline void run_separable_single(const uint8_t *src, uint8_t *dst, uint8_t *scratch_a, uint8_t *scratch_b,
                                 const int H, const int W, const int ksh, const int ksw)
{
    launch_h_pass<Op>(src, scratch_a, H, W, ksw);
    launch_transpose(scratch_a, scratch_b, H, W);
    launch_h_pass<Op>(scratch_b, scratch_a, W, H, ksh);
    launch_transpose(scratch_a, dst, W, H);
}

template<class Op1, class Op2>
inline void run_separable_compound(const uint8_t *src, uint8_t *dst, uint8_t *tmp, uint8_t *tmpT, const int H,
                                   const int W, const int ksh, const int ksw)
{
    // Stage 1: H(Op1) -> transpose -> V(Op1 in transposed domain -> tmp)
    launch_h_pass<Op1>(src, tmp, H, W, ksw);
    launch_transpose(tmp, tmpT, H, W);
    launch_h_pass<Op1>(tmpT, tmp, W, H, ksh);
    // Stage 2: remain in transposed domain for V(Op2), then transpose once before H(Op2)
    launch_h_pass<Op2>(tmp, tmpT, W, H, ksh);
    launch_transpose(tmpT, tmp, W, H);
    launch_h_pass<Op2>(tmp, dst, H, W, ksw);
}

inline void launch_sub(const uint8_t *a, const uint8_t *b, uint8_t *c, const int N)
{
    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS * 16));
    elementwise_sub_u8x16_kernel<<<grid, block>>>(a, b, c, N);
}

inline void check_morph_tensors(const torch::Tensor &src, const torch::Tensor &dst, const torch::Tensor &tmp,
                                const torch::Tensor &tmpT)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmp, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(tmpT, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(tmp)
    CHECK_TORCH_TENSOR_DEVICE(tmpT)
}
} // namespace

void morphology_erode(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                      const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    run_separable_single<MinOp<uint8_t>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), tmp.data_ptr<uint8_t>(),
                                         tmpT.data_ptr<uint8_t>(), src.size(0), src.size(1), ksh, ksw);
}

void morphology_dilate(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                       const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    run_separable_single<MaxOp<uint8_t>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), tmp.data_ptr<uint8_t>(),
                                         tmpT.data_ptr<uint8_t>(), src.size(0), src.size(1), ksh, ksw);
}

void morphology_open(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                     const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    run_separable_compound<MinOp<uint8_t>, MaxOp<uint8_t>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(),
                                                           tmp.data_ptr<uint8_t>(), tmpT.data_ptr<uint8_t>(),
                                                           src.size(0), src.size(1), ksh, ksw);
}

void morphology_close(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                      const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    run_separable_compound<MaxOp<uint8_t>, MinOp<uint8_t>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(),
                                                           tmp.data_ptr<uint8_t>(), tmpT.data_ptr<uint8_t>(),
                                                           src.size(0), src.size(1), ksh, ksw);
}

void morphology_tophat(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                       const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    const int H = src.size(0), W = src.size(1);
    run_separable_compound<MinOp<uint8_t>, MaxOp<uint8_t>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(),
                                                           tmp.data_ptr<uint8_t>(), tmpT.data_ptr<uint8_t>(), H, W,
                                                           ksh, ksw);
    launch_sub(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H * W);
}

void morphology_blackhat(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                         const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    const int H = src.size(0), W = src.size(1);
    run_separable_compound<MaxOp<uint8_t>, MinOp<uint8_t>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(),
                                                           tmp.data_ptr<uint8_t>(), tmpT.data_ptr<uint8_t>(), H, W,
                                                           ksh, ksw);
    launch_sub(dst.data_ptr<uint8_t>(), src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), H * W);
}

void morphology_gradient(torch::Tensor src, torch::Tensor dst, torch::Tensor tmp, torch::Tensor tmpT, const int ksh,
                         const int ksw)
{
    check_morph_tensors(src, dst, tmp, tmpT);
    const int H = src.size(0), W = src.size(1);
    uint8_t  *s = src.data_ptr<uint8_t>();
    uint8_t  *d = dst.data_ptr<uint8_t>();
    uint8_t  *t = tmp.data_ptr<uint8_t>();
    uint8_t  *r = tmpT.data_ptr<uint8_t>();
    run_separable_single<MinOp<uint8_t>>(s, r, t, r, H, W, ksh, ksw);
    run_separable_single<MaxOp<uint8_t>>(s, d, t, d, H, W, ksh, ksw);
    launch_sub(d, r, d, H * W);
}

void morphology_hitmiss(torch::Tensor src, torch::Tensor dst, torch::Tensor kernel, const int ksh, const int ksw)
{
    CHECK_TORCH_TENSOR_DTYPE(src, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(dst, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(kernel, torch::kInt8)
    CHECK_TORCH_TENSOR_DEVICE(src)
    CHECK_TORCH_TENSOR_DEVICE(dst)
    CHECK_TORCH_TENSOR_DEVICE(kernel)
    const int H  = src.size(0);
    const int W  = src.size(1);
    const int CH = src.dim() == 2 ? 1 : src.size(2);
    const int N  = H * W;
    TORCH_CHECK(CH == 1 || CH == 3, "CH must be 1 or 3")
    dim3 block(THREADS);
    dim3 grid(divUp(N, THREADS));
    if (CH == 1)
        hitmiss_kernel<1><<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), kernel.data_ptr<int8_t>(),
                                           ksh, ksw, H, W, N);
    else
        hitmiss_kernel<3><<<grid, block>>>(src.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), kernel.data_ptr<int8_t>(),
                                           ksh, ksw, H, W, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(morphology_erode)
    TORCH_BINDING_COMMON_EXTENSION(morphology_dilate)
    TORCH_BINDING_COMMON_EXTENSION(morphology_open)
    TORCH_BINDING_COMMON_EXTENSION(morphology_close)
    TORCH_BINDING_COMMON_EXTENSION(morphology_tophat)
    TORCH_BINDING_COMMON_EXTENSION(morphology_blackhat)
    TORCH_BINDING_COMMON_EXTENSION(morphology_gradient)
    TORCH_BINDING_COMMON_EXTENSION(morphology_hitmiss)
}
