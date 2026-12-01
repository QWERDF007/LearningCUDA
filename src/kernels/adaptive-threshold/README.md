# AdaptiveThreshold

## 介绍

包含以下内容：

- [x] adaptive_threshold_mean
- [x] adaptive_threshold_gaussian
- [x] adaptive_threshold_percentage

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 adaptive_threshold.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=3, ch=1, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.0946ms, avg: 0.0201ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.2122ms, avg: 0.0202ms
                                        H=1024, W=1024, ksz=3, ch=3, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 54.9123ms, avg: 0.0549ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 54.9421ms, avg: 0.0549ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 48.7027ms, avg: 0.0487ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 48.6028ms, avg: 0.0486ms
                                        H=1024, W=1024, ksz=9, ch=3, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.3462ms, avg: 0.1353ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.7062ms, avg: 0.1357ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 110.3034ms, avg: 0.1103ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 111.4674ms, avg: 0.1115ms
                                        H=1024, W=1024, ksz=15, ch=3, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 331.8338ms, avg: 0.3318ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 329.4191ms, avg: 0.3294ms
```
