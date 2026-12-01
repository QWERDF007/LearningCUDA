# Threshold

## 介绍

包含以下内容：
- [x] threshold_u8_kernel
- [x] threshold_u8_kernel2D (2D布局版本)
- [x] threshold_u8x4_kernel (向量化版本)
- [x] threshold_u8x4_kernel2D (2D布局, 向量化版本)
- [x] threshold_f32_kernel (f32版本)
- [x] threshold_f32_kernel2D
- [x] threshold_f32x4_kernel (f32向量化版本)
- [x] threshold_f32x4_kernel2D

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 threshold.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.4172ms, avg: 0.0044ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0154ms, avg: 0.0040ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.1242ms, avg: 0.0041ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.5044ms, avg: 0.0045ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2.7969ms, avg: 0.0028ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 32.7280ms, avg: 0.0327ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.4172ms, avg: 0.0044ms
                                        H=1024, W=1024, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.4449ms, avg: 0.0074ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.3269ms, avg: 0.0103ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.0280ms, avg: 0.0120ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9.6319ms, avg: 0.0096ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9.6369ms, avg: 0.0096ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.8%, 1e-3: 30.8%, 1e-6: 30.8%, max_diff: 1.0, iters: 1000, time: 9.7957ms, avg: 0.0098ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.2844ms, avg: 0.0103ms
                                        H=1024, W=1024, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5239ms, avg: 0.0315ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.4167ms, avg: 0.0044ms
                                        H=1024, W=1024, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.6370ms, avg: 0.0076ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.2592ms, avg: 0.0103ms
                                        H=1024, W=1024, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.4856ms, avg: 0.0315ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.3626ms, avg: 0.0044ms
                                        H=1024, W=1024, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.6344ms, avg: 0.0076ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.2813ms, avg: 0.0103ms
                                        H=1024, W=1024, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5325ms, avg: 0.0315ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.4150ms, avg: 0.0044ms
                                        H=1024, W=1024, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.3962ms, avg: 0.0074ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.2522ms, avg: 0.0103ms
                                        H=1024, W=1024, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5335ms, avg: 0.0315ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.4036ms, avg: 0.0044ms
                                        H=1024, W=1024, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.6175ms, avg: 0.0076ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.2818ms, avg: 0.0103ms
                                        H=1024, W=1024, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5502ms, avg: 0.0316ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1490ms, avg: 0.0071ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.4685ms, avg: 0.0065ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.5095ms, avg: 0.0065ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.4313ms, avg: 0.0074ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6211ms, avg: 0.0036ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.5%, 1e-3: 49.5%, 1e-6: 49.5%, max_diff: 1.0, iters: 1000, time: 8.5900ms, avg: 0.0086ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1509ms, avg: 0.0072ms
                                        H=1024, W=2048, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4439ms, avg: 0.0174ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.2001ms, avg: 0.0222ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.9049ms, avg: 0.0219ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.9731ms, avg: 0.0220ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.9574ms, avg: 0.0220ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 21.9491ms, avg: 0.0219ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.2323ms, avg: 0.0222ms
                                        H=1024, W=2048, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3194ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1499ms, avg: 0.0071ms
                                        H=1024, W=2048, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6368ms, avg: 0.0176ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.2850ms, avg: 0.0223ms
                                        H=1024, W=2048, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3339ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0515ms, avg: 0.0071ms
                                        H=1024, W=2048, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4761ms, avg: 0.0175ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.2688ms, avg: 0.0223ms
                                        H=1024, W=2048, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3227ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1495ms, avg: 0.0071ms
                                        H=1024, W=2048, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.5176ms, avg: 0.0175ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3424ms, avg: 0.0223ms
                                        H=1024, W=2048, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2736ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1490ms, avg: 0.0071ms
                                        H=1024, W=2048, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6129ms, avg: 0.0176ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3496ms, avg: 0.0223ms
                                        H=1024, W=2048, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3513ms, avg: 0.0614ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8050ms, avg: 0.0198ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.3765ms, avg: 0.0124ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7378ms, avg: 0.0127ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.8488ms, avg: 0.0208ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.0542ms, avg: 0.0121ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 11.0540ms, avg: 0.0111ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7971ms, avg: 0.0198ms
                                        H=1024, W=4096, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.0369ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.5503ms, avg: 0.0426ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.9204ms, avg: 0.0419ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.1603ms, avg: 0.0422ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.1321ms, avg: 0.0421ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 41.9862ms, avg: 0.0420ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.5866ms, avg: 0.0426ms
                                        H=1024, W=4096, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.3504ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.9840ms, avg: 0.0200ms
                                        H=1024, W=4096, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.9604ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.5217ms, avg: 0.0425ms
                                        H=1024, W=4096, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.6124ms, avg: 0.1206ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8226ms, avg: 0.0198ms
                                        H=1024, W=4096, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.9814ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.1557ms, avg: 0.0422ms
                                        H=1024, W=4096, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.5144ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8107ms, avg: 0.0198ms
                                        H=1024, W=4096, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.0172ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2959ms, avg: 0.0423ms
                                        H=1024, W=4096, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.3563ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7442ms, avg: 0.0197ms
                                        H=1024, W=4096, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.9878ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3541ms, avg: 0.0424ms
                                        H=1024, W=4096, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4205ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 202.5096ms, avg: 0.2025ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 118.1207ms, avg: 0.1181ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 122.0870ms, avg: 0.1221ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 228.0333ms, avg: 0.2280ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 115.5336ms, avg: 0.1155ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 114.0299ms, avg: 0.1140ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 203.3994ms, avg: 0.2034ms
                                        H=1024, W=46000, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 355.8791ms, avg: 0.3559ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 202.1828ms, avg: 0.2022ms
                                        H=1024, W=46000, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 355.8421ms, avg: 0.3558ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 202.1632ms, avg: 0.2022ms
                                        H=1024, W=46000, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 354.4710ms, avg: 0.3545ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 202.3833ms, avg: 0.2024ms
                                        H=1024, W=46000, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 355.5944ms, avg: 0.3556ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 201.9696ms, avg: 0.2020ms
                                        H=1024, W=46000, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 355.2294ms, avg: 0.3552ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2165ms, avg: 0.0072ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.5269ms, avg: 0.0065ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.5863ms, avg: 0.0066ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.4956ms, avg: 0.0075ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6495ms, avg: 0.0036ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 8.9738ms, avg: 0.0090ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2155ms, avg: 0.0072ms
                                        H=2048, W=1024, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6117ms, avg: 0.0176ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3768ms, avg: 0.0224ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.9047ms, avg: 0.0219ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.0983ms, avg: 0.0221ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.0172ms, avg: 0.0220ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 21.9810ms, avg: 0.0220ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3823ms, avg: 0.0224ms
                                        H=2048, W=1024, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2373ms, avg: 0.0612ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2107ms, avg: 0.0072ms
                                        H=2048, W=1024, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.5734ms, avg: 0.0176ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3513ms, avg: 0.0224ms
                                        H=2048, W=1024, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2774ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1733ms, avg: 0.0072ms
                                        H=2048, W=1024, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4460ms, avg: 0.0174ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3231ms, avg: 0.0223ms
                                        H=2048, W=1024, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3322ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2076ms, avg: 0.0072ms
                                        H=2048, W=1024, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6609ms, avg: 0.0177ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3336ms, avg: 0.0223ms
                                        H=2048, W=1024, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2280ms, avg: 0.0612ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2074ms, avg: 0.0072ms
                                        H=2048, W=1024, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6148ms, avg: 0.0176ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3730ms, avg: 0.0224ms
                                        H=2048, W=1024, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3513ms, avg: 0.0614ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.2744ms, avg: 0.0203ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.4893ms, avg: 0.0125ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.8825ms, avg: 0.0129ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.0838ms, avg: 0.0211ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.1720ms, avg: 0.0122ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 11.0078ms, avg: 0.0110ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.1869ms, avg: 0.0202ms
                                        H=2048, W=2048, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.0765ms, avg: 0.0331ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.5508ms, avg: 0.0426ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.8119ms, avg: 0.0418ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.1858ms, avg: 0.0422ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.1531ms, avg: 0.0422ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 41.9717ms, avg: 0.0420ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.5904ms, avg: 0.0426ms
                                        H=2048, W=2048, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4910ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.9094ms, avg: 0.0199ms
                                        H=2048, W=2048, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.0842ms, avg: 0.0331ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2263ms, avg: 0.0422ms
                                        H=2048, W=2048, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.3933ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8030ms, avg: 0.0198ms
                                        H=2048, W=2048, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.8946ms, avg: 0.0329ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3360ms, avg: 0.0423ms
                                        H=2048, W=2048, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4507ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8383ms, avg: 0.0198ms
                                        H=2048, W=2048, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.1492ms, avg: 0.0331ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3388ms, avg: 0.0423ms
                                        H=2048, W=2048, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.5053ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7363ms, avg: 0.0197ms
                                        H=2048, W=2048, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.0520ms, avg: 0.0331ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3934ms, avg: 0.0424ms
                                        H=2048, W=2048, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4190ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.6959ms, avg: 0.0377ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.8417ms, avg: 0.0228ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.5236ms, avg: 0.0235ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40.3864ms, avg: 0.0404ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.0668ms, avg: 0.0221ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 22.5282ms, avg: 0.0225ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.6999ms, avg: 0.0377ms
                                        H=2048, W=4096, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.8460ms, avg: 0.0648ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1681ms, avg: 0.0822ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.5384ms, avg: 0.0815ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.9578ms, avg: 0.0820ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.8284ms, avg: 0.0818ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 81.7487ms, avg: 0.0817ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1037ms, avg: 0.0821ms
                                        H=2048, W=4096, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.8089ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 38.0278ms, avg: 0.0380ms
                                        H=2048, W=4096, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.5716ms, avg: 0.0646ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.0713ms, avg: 0.0821ms
                                        H=2048, W=4096, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.7745ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.6728ms, avg: 0.0377ms
                                        H=2048, W=4096, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.5301ms, avg: 0.0645ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1993ms, avg: 0.0822ms
                                        H=2048, W=4096, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.7381ms, avg: 0.2387ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.7884ms, avg: 0.0378ms
                                        H=2048, W=4096, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.5149ms, avg: 0.0645ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.0951ms, avg: 0.0821ms
                                        H=2048, W=4096, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.8546ms, avg: 0.2389ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.7769ms, avg: 0.0378ms
                                        H=2048, W=4096, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.7190ms, avg: 0.0647ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.9767ms, avg: 0.0820ms
                                        H=2048, W=4096, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.7915ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 404.0496ms, avg: 0.4040ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 234.7779ms, avg: 0.2348ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 242.4159ms, avg: 0.2424ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 454.0875ms, avg: 0.4541ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 229.2185ms, avg: 0.2292ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 224.9157ms, avg: 0.2249ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 403.3275ms, avg: 0.4033ms
                                        H=2048, W=46000, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 709.8076ms, avg: 0.7098ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 405.5688ms, avg: 0.4056ms
                                        H=2048, W=46000, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 708.6279ms, avg: 0.7086ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 403.1727ms, avg: 0.4032ms
                                        H=2048, W=46000, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 705.8887ms, avg: 0.7059ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 405.1931ms, avg: 0.4052ms
                                        H=2048, W=46000, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 708.1184ms, avg: 0.7081ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 404.3715ms, avg: 0.4044ms
                                        H=2048, W=46000, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 707.8435ms, avg: 0.7078ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.1383ms, avg: 0.0201ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.4636ms, avg: 0.0125ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.8169ms, avg: 0.0128ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.4291ms, avg: 0.0214ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.0785ms, avg: 0.0121ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 11.0552ms, avg: 0.0111ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.1368ms, avg: 0.0201ms
                                        H=4096, W=1024, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.2530ms, avg: 0.0333ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2902ms, avg: 0.0423ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.6093ms, avg: 0.0416ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.8756ms, avg: 0.0419ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.9047ms, avg: 0.0419ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 42.0330ms, avg: 0.0420ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2990ms, avg: 0.0423ms
                                        H=4096, W=1024, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.5139ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8452ms, avg: 0.0198ms
                                        H=4096, W=1024, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.0060ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3317ms, avg: 0.0423ms
                                        H=4096, W=1024, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.3947ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7334ms, avg: 0.0197ms
                                        H=4096, W=1024, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.1316ms, avg: 0.0331ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3586ms, avg: 0.0424ms
                                        H=4096, W=1024, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.3899ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7368ms, avg: 0.0197ms
                                        H=4096, W=1024, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.1156ms, avg: 0.0331ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.4068ms, avg: 0.0424ms
                                        H=4096, W=1024, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4813ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7918ms, avg: 0.0198ms
                                        H=4096, W=1024, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.1719ms, avg: 0.0332ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.4011ms, avg: 0.0424ms
                                        H=4096, W=1024, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4352ms, avg: 0.1204ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.6978ms, avg: 0.0377ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.8481ms, avg: 0.0228ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.5572ms, avg: 0.0236ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40.5500ms, avg: 0.0405ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.0125ms, avg: 0.0220ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 22.5205ms, avg: 0.0225ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.7114ms, avg: 0.0377ms
                                        H=4096, W=2048, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.6565ms, avg: 0.0647ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1276ms, avg: 0.0821ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.2323ms, avg: 0.0812ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.8906ms, avg: 0.0819ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.8818ms, avg: 0.0819ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.9%, 1e-3: 30.9%, 1e-6: 30.9%, max_diff: 1.0, iters: 1000, time: 81.7404ms, avg: 0.0817ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1431ms, avg: 0.0821ms
                                        H=4096, W=2048, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.8251ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 38.0003ms, avg: 0.0380ms
                                        H=4096, W=2048, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.6262ms, avg: 0.0646ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.0808ms, avg: 0.0821ms
                                        H=4096, W=2048, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.8260ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.7076ms, avg: 0.0377ms
                                        H=4096, W=2048, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.3744ms, avg: 0.0644ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.2144ms, avg: 0.0822ms
                                        H=4096, W=2048, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.7438ms, avg: 0.2387ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.8432ms, avg: 0.0378ms
                                        H=4096, W=2048, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.8353ms, avg: 0.0648ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1457ms, avg: 0.0821ms
                                        H=4096, W=2048, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.8134ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.7707ms, avg: 0.0378ms
                                        H=4096, W=2048, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 64.5137ms, avg: 0.0645ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.9831ms, avg: 0.0820ms
                                        H=4096, W=2048, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.7516ms, avg: 0.2388ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.5941ms, avg: 0.0736ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 43.3679ms, avg: 0.0434ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 44.7438ms, avg: 0.0447ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.2864ms, avg: 0.0783ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.8479ms, avg: 0.0418ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 42.4998ms, avg: 0.0425ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.4751ms, avg: 0.0735ms
                                        H=4096, W=4096, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 127.7268ms, avg: 0.1277ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_BINARY
                                 out_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.3030ms, avg: 0.1613ms
                              out_f32_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 160.7592ms, avg: 0.1608ms
                               out_f32x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.5870ms, avg: 0.1616ms
                            out_f32x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.1457ms, avg: 0.1611ms
                           out_f32_torch: passed: 1e0, 1e-1: 30.8%, 1e-3: 30.8%, 1e-6: 30.8%, max_diff: 1.0, iters: 1000, time: 161.1223ms, avg: 0.1611ms
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.3398ms, avg: 0.1613ms
                                        H=4096, W=4096, ch=3, op=THRESH_BINARY
                          out_f32_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.2879ms, avg: 0.4753ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.4627ms, avg: 0.0735ms
                                        H=4096, W=4096, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 128.3717ms, avg: 0.1284ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.3288ms, avg: 0.1613ms
                                        H=4096, W=4096, ch=3, op=THRESH_BINARY_INV
                      out_f32_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.3339ms, avg: 0.4753ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.1471ms, avg: 0.0731ms
                                        H=4096, W=4096, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 127.1920ms, avg: 0.1272ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.4029ms, avg: 0.1614ms
                                        H=4096, W=4096, ch=3, op=THRESH_TRUNC
                           out_f32_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.4097ms, avg: 0.4754ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.3664ms, avg: 0.0734ms
                                        H=4096, W=4096, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 127.7084ms, avg: 0.1277ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.3691ms, avg: 0.1614ms
                                        H=4096, W=4096, ch=3, op=THRESH_TOZERO
                          out_f32_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.3363ms, avg: 0.4753ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.3838ms, avg: 0.0734ms
                                        H=4096, W=4096, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 127.9466ms, avg: 0.1279ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.3636ms, avg: 0.1614ms
                                        H=4096, W=4096, ch=3, op=THRESH_TOZERO_INV
                      out_f32_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.2500ms, avg: 0.4753ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000, ch=1, op=THRESH_BINARY
                                  out_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 812.0818ms, avg: 0.8121ms
                                out_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 467.4385ms, avg: 0.4674ms
                          out_u8x16_pack: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 483.4855ms, avg: 0.4835ms
                               out_u8_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 908.4761ms, avg: 0.9085ms
                             out_u8x4_2D: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 456.2740ms, avg: 0.4563ms
                            out_u8_torch: passed: 1e3, 1e-1: 49.6%, 1e-3: 49.6%, 1e-6: 49.6%, max_diff: 1.0, iters: 1000, time: 446.3072ms, avg: 0.4463ms
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 810.9219ms, avg: 0.8109ms
                                        H=4096, W=46000, ch=3, op=THRESH_BINARY
                           out_u8_binary: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1423.5921ms, avg: 1.4236ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000, ch=1, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 811.0211ms, avg: 0.8110ms
                                        H=4096, W=46000, ch=3, op=THRESH_BINARY_INV
                       out_u8_binary_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1422.7383ms, avg: 1.4227ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000, ch=1, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 806.8404ms, avg: 0.8068ms
                                        H=4096, W=46000, ch=3, op=THRESH_TRUNC
                            out_u8_trunc: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1414.2652ms, avg: 1.4143ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000, ch=1, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 808.0294ms, avg: 0.8080ms
                                        H=4096, W=46000, ch=3, op=THRESH_TOZERO
                           out_u8_tozero: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1420.6727ms, avg: 1.4207ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000, ch=1, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 809.0091ms, avg: 0.8090ms
                                        H=4096, W=46000, ch=3, op=THRESH_TOZERO_INV
                       out_u8_tozero_inv: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1418.1330ms, avg: 1.4181ms
-------------------------------------------------------------------------------------
```

## FAQ

为什么 float 的向量化没有加速，而 uint8 的有加速？


GPU 内存系统通常以 4 字节、8 字节或更大块为单位进行访问，1 字节访问效率很低

内存带宽利用率差异

uint8_t 情况：
- 单个元素：1 字节
- 向量化后：uchar4 = 4 字节

float 情况：
- 单个元素：4 字节（已经是 GPU 内存系统的基本访问单位）
- 向量化后：float4 = 16 字节

阈值化操作非常简单：只需要一次比较 in[i] > th ? 255 : 0
- 计算开销极小，主要瓶颈是内存访问
- 对于 uint8_t，内存访问是主要瓶颈，向量化能显著改善
- 对于 float，单次 4 字节访问已经比较高效，向量化的收益递减
