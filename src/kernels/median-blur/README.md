# MedianBlur

## 介绍

包含以下内容：

- [x] median_blur (统一调度口：ksz <= 7 使用无分支排序网络/部分选择；ksz >= 9 使用分块 Huang 滑窗直方图)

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
                     out_f32_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7845ms, avg: 0.0128ms
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 11.0261ms, avg: 0.0110ms
                                        H=1024, W=1024, ksz=3, ch=3
                     out_f32_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.9543ms, avg: 0.0320ms
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.8634ms, avg: 0.0229ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=5, ch=1
                     out_f32_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 124.0304ms, avg: 0.1240ms
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 189.3063ms, avg: 0.1893ms
                                        H=1024, W=1024, ksz=5, ch=3
                     out_f32_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1597.1582ms, avg: 1.5972ms
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 566.5193ms, avg: 0.5665ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=7, ch=1
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 562.1798ms, avg: 0.5622ms
                                        H=1024, W=1024, ksz=7, ch=3
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1764.2608ms, avg: 1.7643ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1282.4152ms, avg: 1.2824ms
                                        H=1024, W=1024, ksz=9, ch=3
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 11376.3175ms, avg: 11.3763ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2246.9773ms, avg: 2.2470ms
                                        H=1024, W=1024, ksz=15, ch=3
                      out_u8_median_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 26833.2162ms, avg: 26.8332ms
```
