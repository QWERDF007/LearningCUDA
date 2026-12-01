# MedianBlur

## 介绍

包含以下内容：

- [x] median_blur_float / median_blur_uint8_t (排序网络 / 部分选择排序优化版本)
- [x] median_filter_gray_hist (直方图滑窗版本)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 median_blur.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=3, ch=1
               out_f32_median_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.4784ms, avg: 0.0285ms
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.4572ms, avg: 0.0315ms
                 out_u8_median_blur_hist: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4214.0372ms, avg: 4.2140ms
                                        H=1024, W=1024, ksz=3, ch=3
               out_f32_median_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 77.6906ms, avg: 0.0777ms
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 95.6876ms, avg: 0.0957ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=5, ch=1
               out_f32_median_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 421.2141ms, avg: 0.4212ms
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 201.8313ms, avg: 0.2018ms
                 out_u8_median_blur_hist: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4175.7972ms, avg: 4.1758ms
                                        H=1024, W=1024, ksz=5, ch=3
               out_f32_median_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1884.0129ms, avg: 1.8840ms
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 605.7379ms, avg: 0.6057ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=7, ch=1
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 577.2383ms, avg: 0.5772ms
                 out_u8_median_blur_hist: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4342.1431ms, avg: 4.3421ms
                                        H=1024, W=1024, ksz=7, ch=3
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1853.7428ms, avg: 1.8537ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1595.0723ms, avg: 1.5951ms
                 out_u8_median_blur_hist: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4303.8294ms, avg: 4.3038ms
                                        H=1024, W=1024, ksz=9, ch=3
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5052.6912ms, avg: 5.0527ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 24406.6522ms, avg: 24.4067ms
                 out_u8_median_blur_hist: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5651.7098ms, avg: 5.6517ms
                                        H=1024, W=1024, ksz=15, ch=3
                   out_u8_median_blur_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 128643.4333ms, avg: 128.6434ms
```
