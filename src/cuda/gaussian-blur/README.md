# GaussianBlur

## 介绍

包含以下内容：

- [x] gaussian_blur_float (可分离 float32 2D 32x8 高斯模糊)
- [x] gaussian_blur_uint8_t (ksz <= 9 使用 ufixedpoint16 0% 误差；ksz > 9 使用 float64 分离权重保持 <= 1 LSB 误差)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 gaussian_blur.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 25.6791ms, avg: 0.0257ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.7949ms, avg: 0.0168ms
                                        H=1024, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 64.8525ms, avg: 0.0649ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.7545ms, avg: 0.0418ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 25.9805ms, avg: 0.0260ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.8556ms, avg: 0.0179ms
                                        H=1024, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 64.8556ms, avg: 0.0649ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.9147ms, avg: 0.0419ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 27.8509ms, avg: 0.0279ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.1663ms, avg: 0.0222ms
                                        H=1024, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 65.5067ms, avg: 0.0655ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.4905ms, avg: 0.0425ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 28.7540ms, avg: 0.0288ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.9912ms, avg: 0.0230ms
                                        H=1024, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 65.8960ms, avg: 0.0659ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 46.4158ms, avg: 0.0464ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 38.0173ms, avg: 0.0380ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 183.5654ms, avg: 0.1836ms
                                        H=1024, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 73.6365ms, avg: 0.0736ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 529.8505ms, avg: 0.5299ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 46.6464ms, avg: 0.0466ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.5135ms, avg: 0.0375ms
                                        H=1024, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 124.7661ms, avg: 0.1248ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.0331ms, avg: 0.0790ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 47.1852ms, avg: 0.0472ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.4949ms, avg: 0.0375ms
                                        H=1024, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 124.4991ms, avg: 0.1245ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.2553ms, avg: 0.0793ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 49.9847ms, avg: 0.0500ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 44.0161ms, avg: 0.0440ms
                                        H=1024, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 125.8786ms, avg: 0.1259ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.1753ms, avg: 0.0812ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 52.1777ms, avg: 0.0522ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 45.5549ms, avg: 0.0456ms
                                        H=1024, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 125.6273ms, avg: 0.1256ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 88.5346ms, avg: 0.0885ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 70.5624ms, avg: 0.0706ms
                out_u8_gaussian_blur_sep: passed: 1e1, 1e-1: 16.7%, 1e-3: 16.7%, 1e-6: 16.7%, max_diff: 2.0, iters: 1000, time: 347.3928ms, avg: 0.3474ms
                                        H=1024, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 142.4601ms, avg: 0.1425ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1017.2176ms, avg: 1.0172ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 46.5305ms, avg: 0.0465ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.6041ms, avg: 0.0376ms
                                        H=2048, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 124.9559ms, avg: 0.1250ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.8872ms, avg: 0.0789ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 47.1056ms, avg: 0.0471ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.6687ms, avg: 0.0377ms
                                        H=2048, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 124.5763ms, avg: 0.1246ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.3207ms, avg: 0.0793ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 51.1117ms, avg: 0.0511ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 45.3374ms, avg: 0.0453ms
                                        H=2048, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 126.0192ms, avg: 0.1260ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 80.9698ms, avg: 0.0810ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 52.8760ms, avg: 0.0529ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 45.3472ms, avg: 0.0453ms
                                        H=2048, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 126.0598ms, avg: 0.1261ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 89.6637ms, avg: 0.0897ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 71.6176ms, avg: 0.0716ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 354.8849ms, avg: 0.3549ms
                                        H=2048, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 145.5402ms, avg: 0.1455ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1040.0958ms, avg: 1.0401ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 88.1593ms, avg: 0.0882ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.1119ms, avg: 0.0711ms
                                        H=2048, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 244.0553ms, avg: 0.2441ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.8237ms, avg: 0.1528ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 89.7717ms, avg: 0.0898ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 72.0942ms, avg: 0.0721ms
                                        H=2048, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 243.5708ms, avg: 0.2436ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 153.4057ms, avg: 0.1534ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 97.9643ms, avg: 0.0980ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 87.2121ms, avg: 0.0872ms
                                        H=2048, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 246.1414ms, avg: 0.2461ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.2622ms, avg: 0.1563ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 101.7048ms, avg: 0.1017ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 88.6474ms, avg: 0.0886ms
                                        H=2048, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 244.9572ms, avg: 0.2450ms
                out_u8_gaussian_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 175.2231ms, avg: 0.1752ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 137.9116ms, avg: 0.1379ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.7%, 1e-3: 16.7%, 1e-6: 16.7%, max_diff: 1.0, iters: 1000, time: 685.6701ms, avg: 0.6857ms
                                        H=2048, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
               out_f32_gaussian_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 285.4910ms, avg: 0.2855ms
                out_u8_gaussian_blur_sep: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 2019.3927ms, avg: 2.0194ms
```
