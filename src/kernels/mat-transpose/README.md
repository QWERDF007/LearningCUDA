# MatTranspose

## 介绍

包含以下内容：

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 mat_transpose.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=4096, W=46000
         out_u8_coalesced_read: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 15792.1064ms, avg: 15.7921ms
        out_u8_coalesced_write: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3011.9805ms, avg: 3.0120ms
       out_u8x4_coalesced_read: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14880.4593ms, avg: 14.8805ms
      out_u8x4_coalesced_write: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4777.3590ms, avg: 4.7774ms
     out_u8x16_coalesced_write: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9642.8680ms, avg: 9.6429ms
    out_u8x4_coalesced_read_2d: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5005.4069ms, avg: 5.0054ms
   out_u8x4_coalesced_write_2d: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1450.9816ms, avg: 1.4510ms
  out_u8x16_coalesced_write_2d: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 523.3200ms, avg: 0.5233ms
                 out_u8_shared: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1702.0819ms, avg: 1.7021ms
               out_u8_shared_2: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1888.6795ms, avg: 1.8887ms
-------------------------------------------------------------------------------------
```

## FAQ

### 为什么共享内存添加 1 列填充能避免 bank conflict


```
__shared__ float tile[TILE_DIM][TILE_DIM + 1];
```

1. 共享内存Bank结构

    首先了解GPU共享内存的硬件组织结构：

    - 现代GPU（如V100、A100等）通常有 32个bank
    - 每个bank的宽度是 4字节（一个float）
    - 连续的32个4字节地址分别映射到32个不同的bank
    - Bank ID = (地址 / 4) % 32

    ```
    地址:     0    4    8   12   16  ...  124  128  132  136  ...
    Bank:     0    1    2    3    4  ...   31    0    1    2   ...
    ```

2. Bank冲突的产生

    当一个warp（32个线程）中的多个线程同时访问同一个bank的不同地址时，就会发生bank冲突，导致访问被序列化。
    没有填充的情况：

    内存布局分析：

    - tile[0][0] 地址偏移：0 * 32 + 0 = 0 → Bank 0
    - tile[0][1] 地址偏移：0 * 32 + 1 = 1 → Bank 1
    - tile[0][2] 地址偏移：0 * 32 + 2 = 2 → Bank 2
    - ...
    - tile[0][31] 地址偏移：0 * 32 + 31 = 31 → Bank 31

    这种情况下没有冲突，因为每个线程访问不同的bank。

    问题出现在转置访问时：

    内存布局分析：

    - tile[0][0] 地址偏移：0 * 32 + 0 = 0 → Bank 0
    - tile[1][0] 地址偏移：1 * 32 + 0 = 32 → Bank 0 ❌
    - tile[2][0] 地址偏移：2 * 32 + 0 = 64 → Bank 0 ❌
    - ...
    - tile[31][0] 地址偏移：31 * 32 + 0 = 992 → Bank 0 ❌

    结果：所有32个线程都访问Bank 0，产生32路bank冲突！

3. 添加填充的解决方案

    ```
    __shared__ float tile[32][33];  // 添加+1填充
    ```

    现在每行有33个元素而不是32个：

    转置访问时的内存布局：

    - tile[0][0] 地址偏移：0 * 33 + 0 = 0 → Bank 0
    - tile[1][0] 地址偏移：1 * 33 + 0 = 33 → Bank 1 ✅
    - tile[2][0] 地址偏移：2 * 33 + 0 = 66 → Bank 2 ✅
    - tile[3][0] 地址偏移：3 * 33 + 0 = 99 → Bank 3 ✅
    - ...
    - tile[31][0] 地址偏移：31 * 33 + 0 = 1023 → Bank 31 ✅

    计算验证：

    ```
    Bank ID = (地址偏移 / 4) % 32
    tile[i][0] 的 Bank ID = (i * 33) % 32

    i=0: (0 * 33) % 32 = 0
    i=1: (1 * 33) % 32 = 1  
    i=2: (2 * 33) % 32 = 2
    ...
    i=31: (31 * 33) % 32 = 31
    ```

    因为33和32互质，所以(i * 33) % 32会产生0到31的均匀分布！

4. 为什么选择+1而不是其他数值

    关键在于步长与bank数量互质：

    32个bank，步长是33, gcd(33, 32) = 1（互质）, 这保证了连续的行访问会映射到不同的bank

    如果使用其他数值：

    - +2：步长34，gcd(34, 32) = 2，仍会有冲突
    - +0：步长32，gcd(32, 32) = 32，最大冲突
    - +1：步长33，gcd(33, 32) = 1，无冲突 ✅

5. 实际代码中的体现

    ```c++
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];  // 32x33

    // 读取阶段 - 按行访问，无冲突
    tile[threadIdx.y + j][threadIdx.x] = A[y * W + xIndex];

    // 写入阶段 - 按列访问（转置），由于+1填充，也无冲突
    B[yOut * H + xOut] = tile[threadIdx.x][threadIdx.y + j];
    //                       ^^^^^^^^^^^^^ 这里是转置访问
    ```

6. 性能影响

    - 无填充：32路bank冲突 → 访问时间增加32倍
    - 有填充：无bank冲突 → 共享内存访问达到最大带宽
    - 代价：仅增加3%的共享内存使用量（33/32 ≈ 1.03）

这就是为什么一个简单的+1填充能带来如此显著的性能提升！这是GPU编程中的经典优化技巧，用很小的内存代价换取巨大的性能收益。
