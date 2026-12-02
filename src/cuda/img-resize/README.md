# ImgResize

## 介绍

包含以下内容：

- [x] resize_bilinear_f32 / resize_bilinear_u8 / resize_bilinear_exact_u8 (2D 32x8 + __ldg)
- [x] resize_nearest_f32 / resize_nearest_u8 / resize_nearest_exact_u8 (双精度尺度映射 __double2int_rd)
- [x] resize_bicubic_f32 / resize_bicubic_u8 (Catmull-Rom/Keys 三次插值)
- [x] resize_lanczos_f32 / resize_lanczos_u8 (8-tap Lanczos4 插值)
- [x] resize_area_f32 / resize_area_u8 (区域面积像素重采样：降采样均值 + 升采样像素对齐双线性)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 img_resize.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=100, W=10, S=0.3
-------------------------------------------------------------------------------------
                                        dH=30, dW=3, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 24.4%, max_diff: 7.390976e-06, iters: 1000, time: 5.1330ms, avg: 0.0051ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8627ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 26.7%, max_diff: 6.9737434e-06, iters: 1000, time: 3.6813ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.3411045e-06, iters: 1000, time: 22.4581ms, avg: 0.0225ms
                            out_f32_area: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 1.11%, max_diff: 2.6226044e-06, iters: 1000, time: 5.2900ms, avg: 0.0053ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9315ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8851ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.44%, 1e-3: 4.44%, 1e-6: 4.44%, max_diff: 1.0, iters: 1000, time: 3.8724ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3376ms, avg: 0.0223ms
                             out_u8_area: passed: 1e0, 1e-1: 1.11%, 1e-3: 1.11%, 1e-6: 1.11%, max_diff: 1.0, iters: 1000, time: 11.3234ms, avg: 0.0113ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8711ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8648ms, avg: 0.0039ms
                                        dH=30, dW=3, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 24.1%, max_diff: 6.7949295e-06, iters: 1000, time: 3.9297ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9108ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 24.8%, max_diff: 6.67572e-06, iters: 1000, time: 3.7623ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.3709068e-06, iters: 1000, time: 23.9422ms, avg: 0.0239ms
                            out_f32_area: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 1.11%, max_diff: 2.188608e-06, iters: 1000, time: 8.3972ms, avg: 0.0084ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8711ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9264ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 8.52%, 1e-3: 8.52%, 1e-6: 8.52%, max_diff: 1.0, iters: 1000, time: 3.9288ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.4143ms, avg: 0.0234ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 25.3230ms, avg: 0.0253ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7697ms, avg: 0.0038ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9521ms, avg: 0.0040ms
-------------------------------------------------------------------------------------
                                        H=100, W=10, S=1.3
-------------------------------------------------------------------------------------
                                        dH=130, dW=13, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 23%, max_diff: 1.5616417e-05, iters: 1000, time: 3.5841ms, avg: 0.0036ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6594ms, avg: 0.0037ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 27.3%, max_diff: 2.2292137e-05, iters: 1000, time: 3.5347ms, avg: 0.0035ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4305115e-06, iters: 1000, time: 22.4657ms, avg: 0.0225ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 3.8253ms, avg: 0.0038ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.118%, 1e-3: 0.118%, 1e-6: 0.118%, max_diff: 1.0, iters: 1000, time: 3.9719ms, avg: 0.0040ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0687ms, avg: 0.0041ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.79%, 1e-3: 4.79%, 1e-6: 4.79%, max_diff: 1.0, iters: 1000, time: 3.9512ms, avg: 0.0040ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3303ms, avg: 0.0223ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9683ms, avg: 0.0040ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9981ms, avg: 0.0040ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9668ms, avg: 0.0040ms
                                        dH=130, dW=13, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 20.5%, max_diff: 1.3589859e-05, iters: 1000, time: 3.7366ms, avg: 0.0037ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9418ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 24.3%, max_diff: 2.026558e-05, iters: 1000, time: 3.7652ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0394%, max_diff: 1.66893e-06, iters: 1000, time: 23.5505ms, avg: 0.0236ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.9707ms, avg: 0.0040ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.237%, 1e-3: 0.237%, 1e-6: 0.237%, max_diff: 1.0, iters: 1000, time: 3.9331ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9665ms, avg: 0.0040ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 3.89%, 1e-3: 3.89%, 1e-6: 3.89%, max_diff: 1.0, iters: 1000, time: 3.9419ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.4188ms, avg: 0.0234ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8534ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9036ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9290ms, avg: 0.0039ms
-------------------------------------------------------------------------------------
                                        H=100, W=10, S=1.8
-------------------------------------------------------------------------------------
                                        dH=180, dW=18, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 21.6%, max_diff: 1.168251e-05, iters: 1000, time: 3.8745ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8503ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 27.6%, max_diff: 1.1965632e-05, iters: 1000, time: 3.7762ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0309%, max_diff: 1.5497208e-06, iters: 1000, time: 22.6004ms, avg: 0.0226ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.9158ms, avg: 0.0039ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.185%, 1e-3: 0.185%, 1e-6: 0.185%, max_diff: 1.0, iters: 1000, time: 3.9128ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9343ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 3.95%, 1e-3: 3.95%, 1e-6: 3.95%, max_diff: 1.0, iters: 1000, time: 3.7727ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.6126ms, avg: 0.0226ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9407ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9308ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9419ms, avg: 0.0039ms
                                        dH=180, dW=18, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 21.6%, max_diff: 1.5854836e-05, iters: 1000, time: 3.8074ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8267ms, avg: 0.0038ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 28.2%, max_diff: 1.66893e-05, iters: 1000, time: 3.7551ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.103%, max_diff: 2.1457672e-06, iters: 1000, time: 23.6860ms, avg: 0.0237ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 3.9806ms, avg: 0.0040ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.123%, 1e-3: 0.123%, 1e-6: 0.123%, max_diff: 1.0, iters: 1000, time: 3.9910ms, avg: 0.0040ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9720ms, avg: 0.0040ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.26%, 1e-3: 4.26%, 1e-6: 4.26%, max_diff: 1.0, iters: 1000, time: 4.4266ms, avg: 0.0044ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.5479ms, avg: 0.0235ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0123ms, avg: 0.0040ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9751ms, avg: 0.0040ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0254ms, avg: 0.0040ms
-------------------------------------------------------------------------------------
                                        H=100, W=100, S=0.3
-------------------------------------------------------------------------------------
                                        dH=30, dW=30, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 35.3%, max_diff: 1.7404556e-05, iters: 1000, time: 3.8760ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9249ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 40.6%, max_diff: 1.4781952e-05, iters: 1000, time: 3.9306ms, avg: 0.0039ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.333%, max_diff: 1.9073486e-06, iters: 1000, time: 22.4655ms, avg: 0.0225ms
                            out_f32_area: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 1.67%, max_diff: 3.4570694e-06, iters: 1000, time: 5.2675ms, avg: 0.0053ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9435ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9568ms, avg: 0.0040ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 9.11%, 1e-3: 9.11%, 1e-6: 9.11%, max_diff: 1.0, iters: 1000, time: 3.9392ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3411ms, avg: 0.0223ms
                             out_u8_area: passed: 1e0, 1e-1: 0.333%, 1e-3: 0.333%, 1e-6: 0.333%, max_diff: 1.0, iters: 1000, time: 11.4571ms, avg: 0.0115ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9344ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9364ms, avg: 0.0039ms
                                        dH=30, dW=30, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 33.7%, max_diff: 1.5258789e-05, iters: 1000, time: 3.8970ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8357ms, avg: 0.0038ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 36.2%, max_diff: 1.3798475e-05, iters: 1000, time: 3.8937ms, avg: 0.0039ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0741%, max_diff: 1.5497208e-06, iters: 1000, time: 24.4844ms, avg: 0.0245ms
                            out_f32_area: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.26%, max_diff: 3.3527613e-06, iters: 1000, time: 8.8005ms, avg: 0.0088ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9260ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.1848ms, avg: 0.0042ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 6.96%, 1e-3: 6.96%, 1e-6: 6.96%, max_diff: 1.0, iters: 1000, time: 4.1908ms, avg: 0.0042ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.9395ms, avg: 0.0239ms
                             out_u8_area: passed: 1e0, 1e-1: 0.704%, 1e-3: 0.704%, 1e-6: 0.704%, max_diff: 1.0, iters: 1000, time: 25.2833ms, avg: 0.0253ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9312ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9050ms, avg: 0.0039ms
-------------------------------------------------------------------------------------
                                        H=100, W=100, S=1.3
-------------------------------------------------------------------------------------
                                        dH=130, dW=130, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 36.7%, max_diff: 1.50203705e-05, iters: 1000, time: 3.8841ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7497ms, avg: 0.0037ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 42%, max_diff: 2.2411346e-05, iters: 1000, time: 3.7900ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0355%, max_diff: 1.66893e-06, iters: 1000, time: 28.3033ms, avg: 0.0283ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 4.3605ms, avg: 0.0044ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.201%, 1e-3: 0.201%, 1e-6: 0.201%, max_diff: 1.0, iters: 1000, time: 3.9718ms, avg: 0.0040ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7774ms, avg: 0.0038ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.04%, 1e-3: 4.04%, 1e-6: 4.04%, max_diff: 1.0, iters: 1000, time: 3.8426ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.3740ms, avg: 0.0284ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.3930ms, avg: 0.0044ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9305ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9706ms, avg: 0.0040ms
                                        dH=130, dW=130, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 36.8%, max_diff: 1.8116087e-05, iters: 1000, time: 3.7963ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7048ms, avg: 0.0037ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 42.1%, max_diff: 2.6158988e-05, iters: 1000, time: 3.7261ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0966%, max_diff: 2.026558e-06, iters: 1000, time: 29.4993ms, avg: 0.0295ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 4.4400ms, avg: 0.0044ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.241%, 1e-3: 0.241%, 1e-6: 0.241%, max_diff: 1.0, iters: 1000, time: 3.9544ms, avg: 0.0040ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8312ms, avg: 0.0038ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.16%, 1e-3: 4.16%, 1e-6: 4.16%, max_diff: 1.0, iters: 1000, time: 3.7553ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 29.2859ms, avg: 0.0293ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.4764ms, avg: 0.0045ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8397ms, avg: 0.0038ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8885ms, avg: 0.0039ms
-------------------------------------------------------------------------------------
                                        H=100, W=100, S=1.8
-------------------------------------------------------------------------------------
                                        dH=180, dW=180, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 38%, max_diff: 2.4080276e-05, iters: 1000, time: 3.7602ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8896ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 46%, max_diff: 1.66893e-05, iters: 1000, time: 3.8141ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0309%, max_diff: 1.6912818e-06, iters: 1000, time: 43.1687ms, avg: 0.0432ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 5.9821ms, avg: 0.0060ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.111%, 1e-3: 0.111%, 1e-6: 0.111%, max_diff: 1.0, iters: 1000, time: 3.8197ms, avg: 0.0038ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9223ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.23%, 1e-3: 4.23%, 1e-6: 4.23%, max_diff: 1.0, iters: 1000, time: 3.8790ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 43.4741ms, avg: 0.0435ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.0768ms, avg: 0.0061ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8029ms, avg: 0.0038ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8436ms, avg: 0.0038ms
                                        dH=180, dW=180, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 37.6%, max_diff: 2.2053719e-05, iters: 1000, time: 3.8324ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7208ms, avg: 0.0037ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 46.1%, max_diff: 2.0742416e-05, iters: 1000, time: 3.7148ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0185%, max_diff: 2.1457672e-06, iters: 1000, time: 45.0218ms, avg: 0.0450ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 6.0908ms, avg: 0.0061ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.127%, 1e-3: 0.127%, 1e-6: 0.127%, max_diff: 1.0, iters: 1000, time: 3.8310ms, avg: 0.0038ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8673ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.29%, 1e-3: 4.29%, 1e-6: 4.29%, max_diff: 1.0, iters: 1000, time: 3.8238ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 44.8321ms, avg: 0.0448ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.1100ms, avg: 0.0061ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9319ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0195ms, avg: 0.0040ms
-------------------------------------------------------------------------------------
                                        H=10, W=10, S=0.3
-------------------------------------------------------------------------------------
                                        dH=3, dW=3, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-07, iters: 1000, time: 3.9498ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8675ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.34465e-07, iters: 1000, time: 3.7185ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 9.536743e-07, iters: 1000, time: 10.7827ms, avg: 0.0108ms
                            out_f32_area: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 3.9411ms, avg: 0.0039ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8540ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8082ms, avg: 0.0038ms
                          out_u8_bicubic: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7751ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.6476ms, avg: 0.0106ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.0692ms, avg: 0.0061ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8512ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9165ms, avg: 0.0039ms
                                        dH=3, dW=3, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.066395e-07, iters: 1000, time: 3.9525ms, avg: 0.0040ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8353ms, avg: 0.0038ms
                         out_f32_bicubic: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 9.685755e-07, iters: 1000, time: 3.7308ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.748604e-07, iters: 1000, time: 11.9595ms, avg: 0.0120ms
                            out_f32_area: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 6.6214ms, avg: 0.0066ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9138ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8951ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 22.2%, 1e-3: 22.2%, 1e-6: 22.2%, max_diff: 1.0, iters: 1000, time: 3.8699ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 11.5014ms, avg: 0.0115ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.5258ms, avg: 0.0125ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7954ms, avg: 0.0038ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8098ms, avg: 0.0038ms
-------------------------------------------------------------------------------------
                                        H=10, W=10, S=1.3
-------------------------------------------------------------------------------------
                                        dH=13, dW=13, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1324883e-06, iters: 1000, time: 3.8131ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7639ms, avg: 0.0038ms
                         out_f32_bicubic: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4305115e-06, iters: 1000, time: 3.8032ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 9.536743e-07, iters: 1000, time: 22.3297ms, avg: 0.0223ms
                            out_f32_area: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 3.8752ms, avg: 0.0039ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 2.37%, 1e-3: 2.37%, 1e-6: 2.37%, max_diff: 1.0, iters: 1000, time: 3.7805ms, avg: 0.0038ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0644ms, avg: 0.0041ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 3.55%, 1e-3: 3.55%, 1e-6: 3.55%, max_diff: 1.0, iters: 1000, time: 3.6686ms, avg: 0.0037ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3247ms, avg: 0.0223ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8999ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9269ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8808ms, avg: 0.0039ms
                                        dH=13, dW=13, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-06, iters: 1000, time: 3.9212ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8871ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.592%, max_diff: 2.1457672e-06, iters: 1000, time: 3.8058ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-06, iters: 1000, time: 23.4430ms, avg: 0.0234ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.9303ms, avg: 0.0039ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 1.58%, 1e-3: 1.58%, 1e-6: 1.58%, max_diff: 1.0, iters: 1000, time: 3.7241ms, avg: 0.0037ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6911ms, avg: 0.0037ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 6.11%, 1e-3: 6.11%, 1e-6: 6.11%, max_diff: 1.0, iters: 1000, time: 3.7988ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.3457ms, avg: 0.0233ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8465ms, avg: 0.0038ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7174ms, avg: 0.0037ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7793ms, avg: 0.0038ms
-------------------------------------------------------------------------------------
                                        H=10, W=10, S=1.8
-------------------------------------------------------------------------------------
                                        dH=18, dW=18, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.309%, max_diff: 1.5497208e-06, iters: 1000, time: 3.7363ms, avg: 0.0037ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8065ms, avg: 0.0038ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.926%, max_diff: 1.847744e-06, iters: 1000, time: 3.7266ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4603138e-06, iters: 1000, time: 22.1960ms, avg: 0.0222ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.8286ms, avg: 0.0038ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 1.23%, 1e-3: 1.23%, 1e-6: 1.23%, max_diff: 1.0, iters: 1000, time: 3.7180ms, avg: 0.0037ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6962ms, avg: 0.0037ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 3.4%, 1e-3: 3.4%, 1e-6: 3.4%, max_diff: 1.0, iters: 1000, time: 3.7152ms, avg: 0.0037ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.4123ms, avg: 0.0224ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8695ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6907ms, avg: 0.0037ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7270ms, avg: 0.0037ms
                                        dH=18, dW=18, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-06, iters: 1000, time: 3.9293ms, avg: 0.0039ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9100ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 1.03%, max_diff: 2.6226044e-06, iters: 1000, time: 3.7224ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.514%, max_diff: 1.7285347e-06, iters: 1000, time: 23.1344ms, avg: 0.0231ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.9084ms, avg: 0.0039ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.926%, 1e-3: 0.926%, 1e-6: 0.926%, max_diff: 1.0, iters: 1000, time: 3.8505ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7080ms, avg: 0.0037ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.22%, 1e-3: 4.22%, 1e-6: 4.22%, max_diff: 1.0, iters: 1000, time: 3.7632ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.1348ms, avg: 0.0231ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8880ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6718ms, avg: 0.0037ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6992ms, avg: 0.0037ms
-------------------------------------------------------------------------------------
                                        H=10, W=100, S=0.3
-------------------------------------------------------------------------------------
                                        dH=3, dW=30, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 18.9%, max_diff: 6.3180923e-06, iters: 1000, time: 4.0406ms, avg: 0.0040ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.5726ms, avg: 0.0036ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 23.3%, max_diff: 4.827976e-06, iters: 1000, time: 3.6435ms, avg: 0.0036ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-07, iters: 1000, time: 10.7875ms, avg: 0.0108ms
                            out_f32_area: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.22%, max_diff: 1.6093254e-06, iters: 1000, time: 4.0244ms, avg: 0.0040ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.0339ms, avg: 0.0040ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9513ms, avg: 0.0040ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 11.1%, 1e-3: 11.1%, 1e-6: 11.1%, max_diff: 1.0, iters: 1000, time: 3.8933ms, avg: 0.0039ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.6529ms, avg: 0.0107ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.3419ms, avg: 0.0063ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9214ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8849ms, avg: 0.0039ms
                                        dH=3, dW=30, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 20.4%, max_diff: 7.5101852e-06, iters: 1000, time: 3.8342ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9769ms, avg: 0.0040ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 24.8%, max_diff: 7.4505806e-06, iters: 1000, time: 3.7439ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4901161e-06, iters: 1000, time: 11.9913ms, avg: 0.0120ms
                            out_f32_area: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 1.48%, max_diff: 2.2053719e-06, iters: 1000, time: 7.2052ms, avg: 0.0072ms
                         out_u8_bilinear: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8813ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9500ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 8.89%, 1e-3: 8.89%, 1e-6: 8.89%, max_diff: 1.0, iters: 1000, time: 4.0014ms, avg: 0.0040ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 11.7212ms, avg: 0.0117ms
                             out_u8_area: passed: 1e0, 1e-1: 0.37%, 1e-3: 0.37%, 1e-6: 0.37%, max_diff: 1.0, iters: 1000, time: 12.7952ms, avg: 0.0128ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9619ms, avg: 0.0040ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9897ms, avg: 0.0040ms
-------------------------------------------------------------------------------------
                                        H=10, W=100, S=1.3
-------------------------------------------------------------------------------------
                                        dH=13, dW=130, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 20.4%, max_diff: 1.1891127e-05, iters: 1000, time: 4.0303ms, avg: 0.0040ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9356ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 25.4%, max_diff: 1.6868114e-05, iters: 1000, time: 3.9024ms, avg: 0.0039ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.118%, max_diff: 1.6093254e-06, iters: 1000, time: 22.4934ms, avg: 0.0225ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.9703ms, avg: 0.0040ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 2.54%, 1e-3: 2.54%, 1e-6: 2.54%, max_diff: 1.0, iters: 1000, time: 3.8075ms, avg: 0.0038ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9153ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 5.27%, 1e-3: 5.27%, 1e-6: 5.27%, max_diff: 1.0, iters: 1000, time: 3.7218ms, avg: 0.0037ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3270ms, avg: 0.0223ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9348ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8078ms, avg: 0.0038ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9032ms, avg: 0.0039ms
                                        dH=13, dW=130, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 22.6%, max_diff: 1.6331673e-05, iters: 1000, time: 3.7633ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8762ms, avg: 0.0039ms
                         out_f32_bicubic: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 26.3%, max_diff: 2.4080276e-05, iters: 1000, time: 3.7769ms, avg: 0.0038ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0197%, max_diff: 1.5497208e-06, iters: 1000, time: 24.0753ms, avg: 0.0241ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.9601ms, avg: 0.0040ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 2.37%, 1e-3: 2.37%, 1e-6: 2.37%, max_diff: 1.0, iters: 1000, time: 3.8698ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9079ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.26%, 1e-3: 4.26%, 1e-6: 4.26%, max_diff: 1.0, iters: 1000, time: 3.7092ms, avg: 0.0037ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.6495ms, avg: 0.0236ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9772ms, avg: 0.0040ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8743ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9635ms, avg: 0.0040ms
-------------------------------------------------------------------------------------
                                        H=10, W=100, S=1.8
-------------------------------------------------------------------------------------
                                        dH=18, dW=180, ch=1
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 23.1%, max_diff: 1.4543533e-05, iters: 1000, time: 3.7503ms, avg: 0.0038ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8065ms, avg: 0.0038ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 29.1%, max_diff: 1.4424324e-05, iters: 1000, time: 3.6731ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.0309%, max_diff: 1.6391277e-06, iters: 1000, time: 22.1959ms, avg: 0.0222ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.8999ms, avg: 0.0039ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 0.833%, 1e-3: 0.833%, 1e-6: 0.833%, max_diff: 1.0, iters: 1000, time: 3.9011ms, avg: 0.0039ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8911ms, avg: 0.0039ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 4.35%, 1e-3: 4.35%, 1e-6: 4.35%, max_diff: 1.0, iters: 1000, time: 3.7087ms, avg: 0.0037ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.3874ms, avg: 0.0224ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7758ms, avg: 0.0038ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.6882ms, avg: 0.0037ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7861ms, avg: 0.0038ms
                                        dH=18, dW=180, ch=3
-------------------------------------------------------------------------------------
                        out_f32_bilinear: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 21.4%, max_diff: 1.2814999e-05, iters: 1000, time: 3.6908ms, avg: 0.0037ms
                         out_f32_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7322ms, avg: 0.0037ms
                         out_f32_bicubic: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 27.8%, max_diff: 1.4156103e-05, iters: 1000, time: 3.7026ms, avg: 0.0037ms
                         out_f32_lanczos: passed: 1e-5, 1e-1: 0%, 1e-3: 0%, 1e-6: 0.144%, max_diff: 2.4065375e-06, iters: 1000, time: 23.5348ms, avg: 0.0235ms
                            out_f32_area: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3.8058ms, avg: 0.0038ms
                         out_u8_bilinear: passed: 1e0, 1e-1: 1.28%, 1e-3: 1.28%, 1e-6: 1.28%, max_diff: 1.0, iters: 1000, time: 3.8205ms, avg: 0.0038ms
                          out_u8_nearest: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7943ms, avg: 0.0038ms
                          out_u8_bicubic: passed: 1e0, 1e-1: 3.95%, 1e-3: 3.95%, 1e-6: 3.95%, max_diff: 1.0, iters: 1000, time: 3.8218ms, avg: 0.0038ms
                          out_u8_lanczos: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.1348ms, avg: 0.0231ms
                             out_u8_area: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8858ms, avg: 0.0039ms
                    out_u8_nearest_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.8678ms, avg: 0.0039ms
                   out_u8_bilinear_exact: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.9365ms, avg: 0.0039ms
```

## FAQ

### 为什么计算 `src_x` 和 `src_y` 时先 +0.5 再 -0.5 ？

```c++
    const float fx = (float)src_width / dst_width;
    const float fy = (float)src_height / dst_height;
    const float src_x = (dst_x + 0.5) * fx - 0.5;
    const float src_y = (dst_y + 0.5) * fy - 0.5;
```

**在做缩放/插值时，按中心对齐更精确，可以避免图像整体偏移半个像素**


1. 为什么 +0.5 ？

    像素通常认为是一个 小方格，而不是一个点。在 OpenCV / CUDA 里，像素通常这样定义：

    - (dst_x, dst_y) 是目标图像像素的左上角坐标
    - (dst_x + 0.5, dst_y + 0.5) 是目标像素的中心坐标

2. 缩放比例

    - `fx = (float)src_width / dst_width`
    - `fy = (float)src_height / dst_height`

3. 为什么 -0.5 ？

    因为我们一开始是用目标像素的“中心”坐标去推算源图的位置，在源图里，也要保持“中心对齐”，所以需要再平移 -0.5，保证源图和目标图的像素中心对齐

如果我们不减 0.5，情况是这样的：


#### 4x4 -> 2x2 

源图中心坐标 (4×4)

```
(0.5,0.5)  (1.5,0.5)  (2.5,0.5)  (3.5,0.5)
(0.5,1.5)  (1.5,1.5)  (2.5,1.5)  (3.5,1.5)
(0.5,2.5)  (1.5,2.5)  (2.5,2.5)  (3.5,2.5)
(0.5,3.5)  (1.5,3.5)  (2.5,3.5)  (3.5,3.5)
```

目标中心坐标 (2×2)

```
(0.5,0.5)   (1.5,0.5)
(0.5,1.5)   (1.5,1.5)
```

按照

```
src_x = (dst_x + 0.5) * fx 
src_y = (dst_y + 0.5) * fy
```


目标像素中心 (0.5, 0.5) → 源图坐标 (0.5 * scale, 0.5 * scale)。fx = 2（缩放 2 倍）：就得到源图坐标 (1.0, 1.0)。但是源图的第一个像素的中心应该在 (0.5, 0.5)，这样就出现 整体平移了 0.5 个像素。

目标像素中心 (1.5, 1.5) → 源图坐标 (1.5 * scale, 1.5 * scale)。就得到源图坐标 (3.0, 3.0)。但是源图的像素的中心应该在 (2.5, 2.5)，


按照

```
src_x = (dst_x + 0.5) * fx - 0.5
src_y = (dst_y + 0.5) * fy - 0.5
```

目标像素 (0.5,0.5) 对应到源图的 (0.5, 0.5)
目标像素 (1.5,1.5) 对应到源图的 (1.5, 1.5)


#### 2x2 -> 4x4 

源图中心坐标 (2×2)

```
(0.5,0.5)   (1.5,0.5)
(0.5,1.5)   (1.5,1.5)
```

目标中心坐标 (4×4)

```
(0.5,0.5)  (1.5,0.5)  (2.5,0.5)  (3.5,0.5)
(0.5,1.5)  (1.5,1.5)  (2.5,1.5)  (3.5,1.5)
(0.5,2.5)  (1.5,2.5)  (2.5,2.5)  (3.5,2.5)
(0.5,3.5)  (1.5,3.5)  (2.5,3.5)  (3.5,3.5)
```

目标的像素要靠 插值 去“采样”源图附近的像素，结果可能落在边界外，需要 边界处理。

- 目标像素中心 (0.5, 0.5) → 源图坐标 (-0.25, -0.25)。



#### opencv 原理

```mermaid
graph TB
    A["目标像素 (dx, dy)"] --> B["计算源图像中的浮点坐标"]
    B --> C["fx = (dx+0.5)*scale_x - 0.5<br/>fy = (dy+0.5)*scale_y - 0.5"]
    C --> D["计算整数部分和小数部分"]
    D --> E["sx = floor(fx), fractional_x = fx - sx<br/>sy = floor(fy), fractional_y = fy - sy"]
    E --> F["水平插值系数计算"]
    F --> G["alpha0 = 1 - fractional_x<br/>alpha1 = fractional_x"]
    E --> H["垂直插值系数计算"]
    H --> I["beta0 = 1 - fractional_y<br/>beta1 = fractional_y"]
    G --> J["HResizeLinear<br/>水平插值"]
    I --> K["VResizeLinear<br/>垂直插值"]
    J --> L["temp[x] = src[sx]*alpha0 + src[sx+1]*alpha1"]
    K --> M["dst[x] = temp0[x]*beta0 + temp1[x]*beta1"]
    L --> K
    M --> N["最终像素值"]
```


### 共享内存版本慢很多？

访存特性决定了共享内存不一定有收益

- 原始版本的核函数每个线程只需要访问 4 个源像素 (v1,v2,v3,v4)，访问量极少，而且是高度规则的全局内存访问。
- 这类访问模式 GPU 的 L1/L2 cache 已经能很好地缓存（特别是连续读行时）。

共享内存更适合 卷积/滤波 这类情况：同一个源像素会被多个线程复用。但双线性插值时，每个线程几乎独享那几个像素 → 复用度低。

bank conflict 和动态共享内存开销

- 用 `tile[(ty * tileW + tx) * CH + c]` 这样的 layout，如果 CH 不是 1 的话，容易出现 shared memory bank conflict（尤其是 CH=3 的情况）
