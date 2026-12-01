# AdaptiveThreshold

## 介绍

包含以下内容：

- [x] adaptive_threshold_mean (可分离滑窗均值 + 2D Block 阈值二值化)
- [x] adaptive_threshold_gaussian (可分离 Gaussian UFixed/Float 卷积 + 阈值二值化)
- [x] adaptive_threshold_percentage (可分离积分图统计百分比阈值的 Wellner 自适应阈值)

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
                                        H=1024, W=1024, ksz=3, ch=1, method=ADAPTIVE_THRESH_MEAN_C
          out_u8_adaptive_threshold_mean: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 51.0647ms, avg: 0.0511ms
      out_u8_adaptive_threshold_mean_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 51.0640ms, avg: 0.0511ms
                                        H=1024, W=1024, ksz=3, ch=3, method=ADAPTIVE_THRESH_MEAN_C
          out_u8_adaptive_threshold_mean: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 137.2573ms, avg: 0.1373ms
      out_u8_adaptive_threshold_mean_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 137.4035ms, avg: 0.1374ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1, method=ADAPTIVE_THRESH_MEAN_C
          out_u8_adaptive_threshold_mean: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.1416ms, avg: 0.0561ms
      out_u8_adaptive_threshold_mean_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.1378ms, avg: 0.0561ms
                                        H=1024, W=1024, ksz=9, ch=3, method=ADAPTIVE_THRESH_MEAN_C
          out_u8_adaptive_threshold_mean: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 164.8777ms, avg: 0.1649ms
      out_u8_adaptive_threshold_mean_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 164.2089ms, avg: 0.1642ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1, method=ADAPTIVE_THRESH_MEAN_C
          out_u8_adaptive_threshold_mean: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 63.8101ms, avg: 0.0638ms
      out_u8_adaptive_threshold_mean_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 63.8547ms, avg: 0.0639ms
                                        H=1024, W=1024, ksz=15, ch=3, method=ADAPTIVE_THRESH_MEAN_C
          out_u8_adaptive_threshold_mean: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 254.8542ms, avg: 0.2549ms
      out_u8_adaptive_threshold_mean_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 255.9123ms, avg: 0.2559ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=3, ch=1, method=ADAPTIVE_THRESH_GAUSSIAN_C
      out_u8_adaptive_threshold_gaussian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.1452ms, avg: 0.0201ms
  out_u8_adaptive_threshold_gaussian_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.7033ms, avg: 0.0207ms
                                        H=1024, W=1024, ksz=3, ch=3, method=ADAPTIVE_THRESH_GAUSSIAN_C
      out_u8_adaptive_threshold_gaussian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 52.3734ms, avg: 0.0524ms
  out_u8_adaptive_threshold_gaussian_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 51.8656ms, avg: 0.0519ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1, method=ADAPTIVE_THRESH_GAUSSIAN_C
      out_u8_adaptive_threshold_gaussian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.6873ms, avg: 0.0317ms
  out_u8_adaptive_threshold_gaussian_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.8870ms, avg: 0.0329ms
                                        H=1024, W=1024, ksz=9, ch=3, method=ADAPTIVE_THRESH_GAUSSIAN_C
      out_u8_adaptive_threshold_gaussian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 162.3750ms, avg: 0.1624ms
  out_u8_adaptive_threshold_gaussian_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 162.4072ms, avg: 0.1624ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1, method=ADAPTIVE_THRESH_GAUSSIAN_C
      out_u8_adaptive_threshold_gaussian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 48.0978ms, avg: 0.0481ms
  out_u8_adaptive_threshold_gaussian_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 49.9513ms, avg: 0.0500ms
                                        H=1024, W=1024, ksz=15, ch=3, method=ADAPTIVE_THRESH_GAUSSIAN_C
      out_u8_adaptive_threshold_gaussian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 262.9828ms, avg: 0.2630ms
  out_u8_adaptive_threshold_gaussian_inv: passed: 1e3, 1e-1: 3.18e-05%, 1e-3: 3.18e-05%, 1e-6: 3.18e-05%, max_diff: 1.0, iters: 1000, time: 263.0014ms, avg: 0.2630ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=3, ch=1, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 25.4819ms, avg: 0.0255ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 25.5384ms, avg: 0.0255ms
                                        H=1024, W=1024, ksz=3, ch=3, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.4860ms, avg: 0.0715ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.5446ms, avg: 0.0715ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.1215ms, avg: 0.0281ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.3217ms, avg: 0.0283ms
                                        H=1024, W=1024, ksz=9, ch=3, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 149.6599ms, avg: 0.1497ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 149.4148ms, avg: 0.1494ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40.5271ms, avg: 0.0405ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40.5750ms, avg: 0.0406ms
                                        H=1024, W=1024, ksz=15, ch=3, method=PERCENTAGE
    out_u8_adaptive_threshold_percentage: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 227.8090ms, avg: 0.2278ms
out_u8_adaptive_threshold_percentage_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 228.0629ms, avg: 0.2281ms
```
