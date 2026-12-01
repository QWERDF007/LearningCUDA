# Integral

## 介绍

包含以下内容：

- [x] integral_u8 (uint8 输入积分图，输出 uint32)
- [x] integral_f32 (float32 输入积分图，输出 float32)
- [x] integral_cuda (行/列前缀和积分图)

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
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 0.0577%, 1e-6: 98.5%, max_diff: 0.00236985, iters: 100, time: 63.2119ms, avg: 0.6321ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 46.3028ms, avg: 0.4630ms
                                        H=1024, W=1024, ch=3
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 0.268%, 1e-6: 98.6%, max_diff: 0.00303244, iters: 100, time: 210.8459ms, avg: 2.1085ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 206.0318ms, avg: 2.0603ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 3.96%, 1e-6: 99%, max_diff: 0.00360874, iters: 100, time: 98.2618ms, avg: 0.9826ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 94.8749ms, avg: 0.9487ms
                                        H=1024, W=2048, ch=3
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 4.43%, 1e-6: 99%, max_diff: 0.00355384, iters: 100, time: 335.9370ms, avg: 3.3594ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 323.1165ms, avg: 3.2312ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 1.4%, 1e-6: 99.1%, max_diff: 0.00381245, iters: 100, time: 92.7718ms, avg: 0.9277ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 90.4710ms, avg: 0.9047ms
                                        H=2048, W=1024, ch=3
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 4.4%, 1e-6: 99.1%, max_diff: 0.00429843, iters: 100, time: 308.7571ms, avg: 3.0876ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 303.2377ms, avg: 3.0324ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 20.1%, 1e-6: 99.4%, max_diff: 0.00641521, iters: 100, time: 128.5458ms, avg: 1.2855ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 125.1912ms, avg: 1.2519ms
                                        H=2048, W=2048, ch=3
                                 out_f32: passed: 1e-2, 1e-1: 0%, 1e-3: 10.5%, 1e-6: 99.4%, max_diff: 0.01067869, iters: 100, time: 439.6591ms, avg: 4.3966ms
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 100, time: 428.2954ms, avg: 4.2830ms
```
