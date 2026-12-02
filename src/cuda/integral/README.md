# Integral

## 介绍

包含以下内容：

- [x] integral_u8 (uint8 输入并行扫描积分图，输出 uint32)
- [x] integral_f32 (float32 输入 double 精度扫描积分图，消除大尺寸累加误差)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 integral.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 65.3%, max_diff: 6.09667322e-05, iters: 100, time: 20.1628ms, avg: 0.2016ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 6.2006ms, avg: 0.0620ms
                                        H=1024, W=1024, ch=3
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 72.4%, max_diff: 6.10339634e-05, iters: 100, time: 36.0429ms, avg: 0.3604ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 12.2077ms, avg: 0.1221ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 69%, max_diff: 6.10092322e-05, iters: 100, time: 27.8225ms, avg: 0.2782ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 10.7293ms, avg: 0.1073ms
                                        H=1024, W=2048, ch=3
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 74.8%, max_diff: 0.00012204, iters: 100, time: 59.8707ms, avg: 0.5987ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 16.9411ms, avg: 0.1694ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 84.9%, max_diff: 0.00012207, iters: 100, time: 39.2737ms, avg: 0.3927ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 17.5798ms, avg: 0.1758ms
                                        H=2048, W=1024, ch=3
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 79.6%, max_diff: 0.00012206, iters: 100, time: 69.5443ms, avg: 0.6954ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 23.2818ms, avg: 0.2328ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 78.5%, max_diff: 0.00012207, iters: 100, time: 52.6178ms, avg: 0.5262ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 20.2224ms, avg: 0.2022ms
                                        H=2048, W=2048, ch=3
                                 out_f32: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 81.4%, max_diff: 0.00012207, iters: 100, time: 115.6020ms, avg: 1.1560ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 32.6853ms, avg: 0.3269ms
```
