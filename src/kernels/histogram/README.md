# Histogram

## 介绍

包含以下内容：
- [x] histogram_u8
- [x] histogram_u8_2D (2D布局版本)
- [x] histogram_u8x4 (向量化版本)
- [x] histogram_u8x4_2D (2D布局, 向量化版本)
- [x] histogram_i32 (int32版本)
- [x] histogram_i32x4 (int32向量化版本)
- [x] histogram_u8x4_shared (u8共享内存版本)
- [x] histogram_u8x4_warp_kernel (u8共享内存, warp级别优化版本)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 histogram.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024
            out_u8: (True), iters: 1000, time: 274.3964ms, avg: 0.2744ms
          out_u8x4: (True), iters: 1000, time: 274.3955ms, avg: 0.2744ms
         out_u8_2D: (True), iters: 1000, time: 274.6127ms, avg: 0.2746ms
       out_u8x4_2D: (True), iters: 1000, time: 274.4961ms, avg: 0.2745ms
   out_u8x4_shared: (True), iters: 1000, time: 14.0104ms, avg: 0.0140ms
     out_u8x4_warp: (True), iters: 1000, time: 9.0137ms, avg: 0.0090ms
      out_u8_torch: (True), iters: 1000, time: 14.5652ms, avg: 0.0146ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 129.0600ms, avg: 0.1291ms
         out_i32x4: (True), iters: 1000, time: 128.9151ms, avg: 0.1289ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048
            out_u8: (True), iters: 1000, time: 545.3715ms, avg: 0.5454ms
          out_u8x4: (True), iters: 1000, time: 545.5070ms, avg: 0.5455ms
         out_u8_2D: (True), iters: 1000, time: 545.8481ms, avg: 0.5458ms
       out_u8x4_2D: (True), iters: 1000, time: 545.6145ms, avg: 0.5456ms
   out_u8x4_shared: (True), iters: 1000, time: 24.9255ms, avg: 0.0249ms
     out_u8x4_warp: (True), iters: 1000, time: 9.4371ms, avg: 0.0094ms
      out_u8_torch: (True), iters: 1000, time: 25.0587ms, avg: 0.0251ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 236.6562ms, avg: 0.2367ms
         out_i32x4: (True), iters: 1000, time: 237.0532ms, avg: 0.2371ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096
            out_u8: (True), iters: 1000, time: 1087.7604ms, avg: 1.0878ms
          out_u8x4: (True), iters: 1000, time: 1087.9300ms, avg: 1.0879ms
         out_u8_2D: (True), iters: 1000, time: 1088.7444ms, avg: 1.0887ms
       out_u8x4_2D: (True), iters: 1000, time: 1087.7404ms, avg: 1.0877ms
   out_u8x4_shared: (True), iters: 1000, time: 46.7167ms, avg: 0.0467ms
     out_u8x4_warp: (True), iters: 1000, time: 10.3772ms, avg: 0.0104ms
      out_u8_torch: (True), iters: 1000, time: 43.5712ms, avg: 0.0436ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 450.5947ms, avg: 0.4506ms
         out_i32x4: (True), iters: 1000, time: 450.9587ms, avg: 0.4510ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000
            out_u8: (True), iters: 1000, time: 12189.8172ms, avg: 12.1898ms
          out_u8x4: (True), iters: 1000, time: 12189.8630ms, avg: 12.1899ms
         out_u8_2D: (True), iters: 1000, time: 12203.8743ms, avg: 12.2039ms
       out_u8x4_2D: (True), iters: 1000, time: 12195.9260ms, avg: 12.1959ms
   out_u8x4_shared: (True), iters: 1000, time: 495.9261ms, avg: 0.4959ms
     out_u8x4_warp: (True), iters: 1000, time: 82.5565ms, avg: 0.0826ms
      out_u8_torch: (True), iters: 1000, time: 455.7891ms, avg: 0.4558ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024
            out_u8: (True), iters: 1000, time: 549.8025ms, avg: 0.5498ms
          out_u8x4: (True), iters: 1000, time: 550.1013ms, avg: 0.5501ms
         out_u8_2D: (True), iters: 1000, time: 550.3023ms, avg: 0.5503ms
       out_u8x4_2D: (True), iters: 1000, time: 550.1845ms, avg: 0.5502ms
   out_u8x4_shared: (True), iters: 1000, time: 25.1141ms, avg: 0.0251ms
     out_u8x4_warp: (True), iters: 1000, time: 9.5139ms, avg: 0.0095ms
      out_u8_torch: (True), iters: 1000, time: 25.3487ms, avg: 0.0253ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 237.6559ms, avg: 0.2377ms
         out_i32x4: (True), iters: 1000, time: 238.0600ms, avg: 0.2381ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048
            out_u8: (True), iters: 1000, time: 1096.9837ms, avg: 1.0970ms
          out_u8x4: (True), iters: 1000, time: 1097.2388ms, avg: 1.0972ms
         out_u8_2D: (True), iters: 1000, time: 1098.0997ms, avg: 1.0981ms
       out_u8x4_2D: (True), iters: 1000, time: 1097.2521ms, avg: 1.0973ms
   out_u8x4_shared: (True), iters: 1000, time: 47.1084ms, avg: 0.0471ms
     out_u8x4_warp: (True), iters: 1000, time: 10.4563ms, avg: 0.0105ms
      out_u8_torch: (True), iters: 1000, time: 44.0760ms, avg: 0.0441ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 452.0123ms, avg: 0.4520ms
         out_i32x4: (True), iters: 1000, time: 452.3349ms, avg: 0.4523ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096
            out_u8: (True), iters: 1000, time: 2191.3443ms, avg: 2.1913ms
          out_u8x4: (True), iters: 1000, time: 2191.4473ms, avg: 2.1914ms
         out_u8_2D: (True), iters: 1000, time: 2193.6014ms, avg: 2.1936ms
       out_u8x4_2D: (True), iters: 1000, time: 2191.5469ms, avg: 2.1915ms
   out_u8x4_shared: (True), iters: 1000, time: 91.4462ms, avg: 0.0914ms
     out_u8x4_warp: (True), iters: 1000, time: 21.4963ms, avg: 0.0215ms
      out_u8_torch: (True), iters: 1000, time: 84.4462ms, avg: 0.0844ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 879.9264ms, avg: 0.8799ms
         out_i32x4: (True), iters: 1000, time: 880.1699ms, avg: 0.8802ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000
            out_u8: (True), iters: 1000, time: 24572.9804ms, avg: 24.5730ms
          out_u8x4: (True), iters: 1000, time: 24574.8861ms, avg: 24.5749ms
         out_u8_2D: (True), iters: 1000, time: 24600.2514ms, avg: 24.6003ms
       out_u8x4_2D: (True), iters: 1000, time: 24590.5864ms, avg: 24.5906ms
   out_u8x4_shared: (True), iters: 1000, time: 991.0135ms, avg: 0.9910ms
     out_u8x4_warp: (True), iters: 1000, time: 157.6977ms, avg: 0.1577ms
      out_u8_torch: (True), iters: 1000, time: 913.5675ms, avg: 0.9136ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024
            out_u8: (True), iters: 1000, time: 1096.8435ms, avg: 1.0968ms
          out_u8x4: (True), iters: 1000, time: 1097.3439ms, avg: 1.0973ms
         out_u8_2D: (True), iters: 1000, time: 1097.8076ms, avg: 1.0978ms
       out_u8x4_2D: (True), iters: 1000, time: 1097.3732ms, avg: 1.0974ms
   out_u8x4_shared: (True), iters: 1000, time: 47.0915ms, avg: 0.0471ms
     out_u8x4_warp: (True), iters: 1000, time: 10.4606ms, avg: 0.0105ms
      out_u8_torch: (True), iters: 1000, time: 43.7236ms, avg: 0.0437ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 452.0819ms, avg: 0.4521ms
         out_i32x4: (True), iters: 1000, time: 453.2082ms, avg: 0.4532ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048
            out_u8: (True), iters: 1000, time: 2191.8576ms, avg: 2.1919ms
          out_u8x4: (True), iters: 1000, time: 2192.3165ms, avg: 2.1923ms
         out_u8_2D: (True), iters: 1000, time: 2193.8558ms, avg: 2.1939ms
       out_u8x4_2D: (True), iters: 1000, time: 2192.6415ms, avg: 2.1926ms
   out_u8x4_shared: (True), iters: 1000, time: 91.4495ms, avg: 0.0914ms
     out_u8x4_warp: (True), iters: 1000, time: 21.5330ms, avg: 0.0215ms
      out_u8_torch: (True), iters: 1000, time: 84.8761ms, avg: 0.0849ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 882.4298ms, avg: 0.8824ms
         out_i32x4: (True), iters: 1000, time: 881.4652ms, avg: 0.8815ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096
            out_u8: (True), iters: 1000, time: 4380.5916ms, avg: 4.3806ms
          out_u8x4: (True), iters: 1000, time: 4379.9918ms, avg: 4.3800ms
         out_u8_2D: (True), iters: 1000, time: 4384.9318ms, avg: 4.3849ms
       out_u8x4_2D: (True), iters: 1000, time: 4380.4166ms, avg: 4.3804ms
   out_u8x4_shared: (True), iters: 1000, time: 179.5242ms, avg: 0.1795ms
     out_u8x4_warp: (True), iters: 1000, time: 34.7323ms, avg: 0.0347ms
      out_u8_torch: (True), iters: 1000, time: 165.2350ms, avg: 0.1652ms
-------------------------------------------------------------------------------------
           out_i32: (True), iters: 1000, time: 1735.1527ms, avg: 1.7352ms
         out_i32x4: (True), iters: 1000, time: 1734.3869ms, avg: 1.7344ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000
            out_u8: (True), iters: 1000, time: 49141.6435ms, avg: 49.1416ms
          out_u8x4: (True), iters: 1000, time: 49140.4438ms, avg: 49.1404ms
         out_u8_2D: (True), iters: 1000, time: 49199.4808ms, avg: 49.1995ms
       out_u8x4_2D: (True), iters: 1000, time: 49173.7666ms, avg: 49.1738ms
   out_u8x4_shared: (True), iters: 1000, time: 1978.6234ms, avg: 1.9786ms
     out_u8x4_warp: (True), iters: 1000, time: 309.3467ms, avg: 0.3093ms
      out_u8_torch: (True), iters: 1000, time: 1823.3132ms, avg: 1.8233ms
-------------------------------------------------------------------------------------
```

## FAQ

### 为什么向量化没有加速？

关键问题：
- 向量化版本虽然减少了内存访问次数（从 4 次变 1 次），但增加了原子操作次数（从 1 次变 4 次）
- 原子操作比内存访问更昂贵，特别是当多个线程竞争同一个内存位置时

### 为什么共享内存有加速？

1. 延迟差异（降低 20-40倍）
   - 全局内存原子操作：~400-800 个时钟周期
   - 共享内存原子操作：~20-30 个时钟周期
2. 竞争减少
   - 基础版本：所有线程块（可能数万个）都竞争同一个全局内存位置
   - 共享内存版本：线程块内部先在共享内存中累积，减少全局竞争

### 为什么warp级别优化比基础版快上百倍？

1. ==原子操作竞争极大减少（竞争减少数百倍）==
   - 基础版本：所有线程（可能数万个）竞争 256 个全局内存位置
   - Warp版本：每 32 个线程竞争 256 个共享内存位置
2. 内存层次优化
   - 基础版本：直接访问全局内存
   - Warp版本：每 32 个线程竞争 256 个共享内存位置
3. 合并访问模式
   - 向量化读取：`reinterpret_cast<const uchar4 *>(in)[idx4]`
   - 连续内存访问，充分利用内存带宽

**关键**

直方图计算的性能瓶颈不是计算，而是原子操作的竞争。Warp级别优化通过将竞争从"数万线程竞争 256 个位置"优化为"32 线程竞争 256 个位置"，实现了质的飞跃。

**缺点**

1. 内存消耗增加16倍

```C++
// 共享内存版本
__shared__ int local_hist[256];  // 256 × 4 bytes = 1KB

// Warp级别版本 (THREADS=512)
constexpr int WARPS_PER_BLOCK = 512 / 32 = 16;
__shared__ int s_hist[16 * 256];  // 16 × 256 × 4 bytes = 16KB
```

2. 代码复杂度提升
3. 扩展性差，只适用于bin数量固定且较小的情况
