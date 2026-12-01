#include "common.cuh"

#define TILE_DIM   32
#define BLOCK_ROWS 8

/**
 * @brief 2D 向量化 uint8 转置核函数（当 H 为 16 倍数时，每次写入连续 16 字节 uint4）
 */
__global__ void mat_transpose_u8x16_coalesced_write_2d_kernel(const uint8_t *__restrict__ A, uint8_t *__restrict__ B,
                                                              const int H, const int W)
{
    const int x  = blockIdx.x * blockDim.x + threadIdx.x;
    const int y  = blockIdx.y * blockDim.y + threadIdx.y;
    const int ax = x;
    const int ay = y * 16;

    if (ax >= W || ay + 15 >= H)
        return;

    uint8_t pack[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        pack[i] = A[(ay + i) * W + ax];
    }
    reinterpret_cast<uint4 *>(B)[x * (H / 16) + y] = *reinterpret_cast<const uint4 *>(pack);
}

/**
 * @brief 共享内存防 bank-conflict 分块转置核函数（支持任意尺寸 H, W）
 */
template<typename T>
__global__ void mat_transpose_shared_kernel(const T *__restrict__ A, T *__restrict__ B, const int H, const int W)
{
    __shared__ T tile[TILE_DIM][TILE_DIM + 1];

    const int xIndex = blockIdx.x * TILE_DIM + threadIdx.x;
    const int yIndex = blockIdx.y * TILE_DIM + threadIdx.y;

#pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
    {
        const int y = yIndex + j;
        if (xIndex < W && y < H)
        {
            tile[threadIdx.y + j][threadIdx.x] = A[y * W + xIndex];
        }
    }
    __syncthreads();

    const int transposed_xIndex = blockIdx.y * TILE_DIM + threadIdx.x;
    const int transposed_yIndex = blockIdx.x * TILE_DIM + threadIdx.y;

#pragma unroll
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
    {
        const int yOut = transposed_yIndex + j;
        const int xOut = transposed_xIndex;
        if (xOut < H && yOut < W)
        {
            B[yOut * H + xOut] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

void mat_transpose_uint8_t(torch::Tensor x, torch::Tensor y)
{
    CHECK_TORCH_TENSOR_DTYPE(x, torch::kUInt8)
    CHECK_TORCH_TENSOR_DTYPE(y, torch::kUInt8)
    CHECK_TORCH_TENSOR_DEVICE(x)
    CHECK_TORCH_TENSOR_DEVICE(y)

    const int H = x.size(0);
    const int W = x.size(1);
    TORCH_CHECK(y.size(0) == W && y.size(1) == H, "Output shape must be transposed");

    dim3 block(TILE_DIM, BLOCK_ROWS);
    if ((H & 15) == 0)
    {
        dim3 grid(divUp(W, block.x), divUp(H, block.y * 16));
        mat_transpose_u8x16_coalesced_write_2d_kernel<<<grid, block>>>(x.data_ptr<uint8_t>(), y.data_ptr<uint8_t>(), H,
                                                                       W);
    }
    else
    {
        dim3 grid(divUp(W, TILE_DIM), divUp(H, TILE_DIM));
        mat_transpose_shared_kernel<uint8_t><<<grid, block>>>(x.data_ptr<uint8_t>(), y.data_ptr<uint8_t>(), H, W);
    }
}

void mat_transpose_float(torch::Tensor x, torch::Tensor y)
{
    CHECK_TORCH_TENSOR_DTYPE(x, torch::kFloat32)
    CHECK_TORCH_TENSOR_DTYPE(y, torch::kFloat32)
    CHECK_TORCH_TENSOR_DEVICE(x)
    CHECK_TORCH_TENSOR_DEVICE(y)

    const int H = x.size(0);
    const int W = x.size(1);
    TORCH_CHECK(y.size(0) == W && y.size(1) == H, "Output shape must be transposed");

    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid(divUp(W, TILE_DIM), divUp(H, TILE_DIM));
    mat_transpose_shared_kernel<float><<<grid, block>>>(x.data_ptr<float>(), y.data_ptr<float>(), H, W);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    TORCH_BINDING_COMMON_EXTENSION(mat_transpose_uint8_t)
    TORCH_BINDING_COMMON_EXTENSION(mat_transpose_float)
}
