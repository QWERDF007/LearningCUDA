# Blur

## 介绍

包含以下内容：

- [x] blur_float / blur_uint8_t (可分离 1D 水平/垂直均值滤波，2D 32x8 Block + __ldg + 内区无分支优化)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 blur.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 25.3894ms, avg: 0.0254ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.2308ms, avg: 0.0162ms
                                        H=1024, W=1024, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 65.0501ms, avg: 0.0651ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.5323ms, avg: 0.0415ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 25.3778ms, avg: 0.0254ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 15.1827ms, avg: 0.0152ms
                                        H=1024, W=1024, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 64.8618ms, avg: 0.0649ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.6691ms, avg: 0.0417ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 26.4339ms, avg: 0.0264ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.4697ms, avg: 0.0195ms
                                        H=1024, W=1024, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 65.9389ms, avg: 0.0659ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3107ms, avg: 0.0423ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 26.0894ms, avg: 0.0261ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6847ms, avg: 0.0177ms
                                        H=1024, W=1024, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 65.3384ms, avg: 0.0653ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.6784ms, avg: 0.0427ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 30.5514ms, avg: 0.0306ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 24.0395ms, avg: 0.0240ms
                                        H=1024, W=1024, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 66.4544ms, avg: 0.0665ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 54.0521ms, avg: 0.0541ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 46.4039ms, avg: 0.0464ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.5291ms, avg: 0.0365ms
                                        H=1024, W=2048, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 124.7149ms, avg: 0.1247ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.7714ms, avg: 0.0788ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 46.0181ms, avg: 0.0460ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.4821ms, avg: 0.0365ms
                                        H=1024, W=2048, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 124.4192ms, avg: 0.1244ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.7261ms, avg: 0.0787ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 47.8392ms, avg: 0.0478ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.8625ms, avg: 0.0419ms
                                        H=1024, W=2048, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 125.7908ms, avg: 0.1258ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.8731ms, avg: 0.0799ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 47.5986ms, avg: 0.0476ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 38.9836ms, avg: 0.0390ms
                                        H=1024, W=2048, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 124.8412ms, avg: 0.1248ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 80.6751ms, avg: 0.0807ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 55.0480ms, avg: 0.0550ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 50.1432ms, avg: 0.0501ms
                                        H=1024, W=2048, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 125.8912ms, avg: 0.1259ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 104.9690ms, avg: 0.1050ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 88.1908ms, avg: 0.0882ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 70.4067ms, avg: 0.0704ms
                                        H=1024, W=4096, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 243.6712ms, avg: 0.2437ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.4870ms, avg: 0.1525ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 88.1546ms, avg: 0.0882ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 69.6979ms, avg: 0.0697ms
                                        H=1024, W=4096, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 243.3181ms, avg: 0.2433ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.5700ms, avg: 0.1526ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 93.0650ms, avg: 0.0931ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.4302ms, avg: 0.0814ms
                                        H=1024, W=4096, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 245.6481ms, avg: 0.2456ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 154.0992ms, avg: 0.1541ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 92.3991ms, avg: 0.0924ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 74.3601ms, avg: 0.0744ms
                                        H=1024, W=4096, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 243.1855ms, avg: 0.2432ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 155.7171ms, avg: 0.1557ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 113.9135ms, avg: 0.1139ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 100.0865ms, avg: 0.1001ms
                                        H=1024, W=4096, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 246.1004ms, avg: 0.2461ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 204.8218ms, avg: 0.2048ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 46.2828ms, avg: 0.0463ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.8674ms, avg: 0.0369ms
                                        H=2048, W=1024, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 124.9599ms, avg: 0.1250ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.6653ms, avg: 0.0787ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 46.1624ms, avg: 0.0462ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.7136ms, avg: 0.0367ms
                                        H=2048, W=1024, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 124.5413ms, avg: 0.1245ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.7995ms, avg: 0.0788ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 47.8208ms, avg: 0.0478ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.1543ms, avg: 0.0422ms
                                        H=2048, W=1024, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 126.0152ms, avg: 0.1260ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.6192ms, avg: 0.0796ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 47.3766ms, avg: 0.0474ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 38.9037ms, avg: 0.0389ms
                                        H=2048, W=1024, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 125.1032ms, avg: 0.1251ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 80.9934ms, avg: 0.0810ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 55.4681ms, avg: 0.0555ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 50.3371ms, avg: 0.0503ms
                                        H=2048, W=1024, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 127.1923ms, avg: 0.1272ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 105.5169ms, avg: 0.1055ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 87.7204ms, avg: 0.0877ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 69.2225ms, avg: 0.0692ms
                                        H=2048, W=2048, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 243.6478ms, avg: 0.2436ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.5562ms, avg: 0.1526ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 87.6553ms, avg: 0.0877ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 69.0548ms, avg: 0.0691ms
                                        H=2048, W=2048, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 243.2714ms, avg: 0.2433ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.8368ms, avg: 0.1528ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 91.6636ms, avg: 0.0917ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 80.4811ms, avg: 0.0805ms
                                        H=2048, W=2048, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 245.9948ms, avg: 0.2460ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 153.8985ms, avg: 0.1539ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 90.6632ms, avg: 0.0907ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.2851ms, avg: 0.0733ms
                                        H=2048, W=2048, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 243.6669ms, avg: 0.2437ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.0302ms, avg: 0.1560ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 108.2325ms, avg: 0.1082ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 97.3053ms, avg: 0.0973ms
                                        H=2048, W=2048, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 245.1797ms, avg: 0.2452ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 207.3188ms, avg: 0.2073ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 171.8156ms, avg: 0.1718ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 137.7685ms, avg: 0.1378ms
                                        H=2048, W=4096, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 483.1703ms, avg: 0.4832ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 300.2760ms, avg: 0.3003ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 172.4339ms, avg: 0.1724ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 136.6661ms, avg: 0.1367ms
                                        H=2048, W=4096, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 482.1355ms, avg: 0.4821ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 300.6113ms, avg: 0.3006ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 183.6295ms, avg: 0.1836ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 162.1032ms, avg: 0.1621ms
                                        H=2048, W=4096, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 486.6610ms, avg: 0.4867ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 302.3698ms, avg: 0.3024ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 181.0629ms, avg: 0.1811ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 146.4560ms, avg: 0.1465ms
                                        H=2048, W=4096, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 480.8156ms, avg: 0.4808ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 305.6684ms, avg: 0.3057ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 226.1047ms, avg: 0.2261ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 197.1943ms, avg: 0.1972ms
                                        H=2048, W=4096, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 488.4024ms, avg: 0.4884ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 411.3564ms, avg: 0.4114ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 88.2664ms, avg: 0.0883ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 69.4675ms, avg: 0.0695ms
                                        H=4096, W=1024, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 243.7203ms, avg: 0.2437ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.6468ms, avg: 0.1526ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 88.2142ms, avg: 0.0882ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 69.0863ms, avg: 0.0691ms
                                        H=4096, W=1024, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 243.2287ms, avg: 0.2432ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.8943ms, avg: 0.1529ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 92.3111ms, avg: 0.0923ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.0339ms, avg: 0.0820ms
                                        H=4096, W=1024, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 245.9333ms, avg: 0.2459ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 154.1622ms, avg: 0.1542ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 91.4245ms, avg: 0.0914ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 74.7406ms, avg: 0.0747ms
                                        H=4096, W=1024, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 243.9818ms, avg: 0.2440ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.8284ms, avg: 0.1568ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 110.0507ms, avg: 0.1101ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 97.5683ms, avg: 0.0976ms
                                        H=4096, W=1024, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 246.9695ms, avg: 0.2470ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 211.8146ms, avg: 0.2118ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 171.2520ms, avg: 0.1713ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.4883ms, avg: 0.1355ms
                                        H=4096, W=2048, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 483.1545ms, avg: 0.4832ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 300.2663ms, avg: 0.3003ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 171.1674ms, avg: 0.1712ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.3209ms, avg: 0.1353ms
                                        H=4096, W=2048, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 482.2481ms, avg: 0.4822ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 300.4179ms, avg: 0.3004ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 179.6546ms, avg: 0.1797ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 159.6935ms, avg: 0.1597ms
                                        H=4096, W=2048, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 486.7067ms, avg: 0.4867ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 301.6703ms, avg: 0.3017ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 177.1846ms, avg: 0.1772ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 145.0579ms, avg: 0.1451ms
                                        H=4096, W=2048, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 481.0846ms, avg: 0.4811ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 306.3378ms, avg: 0.3063ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 214.7305ms, avg: 0.2147ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 192.1182ms, avg: 0.1921ms
                                        H=4096, W=2048, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 485.9805ms, avg: 0.4860ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 413.3418ms, avg: 0.4133ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=3, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 339.9611ms, avg: 0.3400ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 273.3374ms, avg: 0.2733ms
                                        H=4096, W=4096, ksz=3, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 965.7016ms, avg: 0.9657ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 594.4970ms, avg: 0.5945ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=5, ch=1
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 340.8964ms, avg: 0.3409ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 270.2982ms, avg: 0.2703ms
                                        H=4096, W=4096, ksz=5, ch=3
                        out_f32_blur_sep: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 960.9845ms, avg: 0.9610ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 594.8904ms, avg: 0.5949ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=7, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 363.1825ms, avg: 0.3632ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 319.8712ms, avg: 0.3199ms
                                        H=4096, W=4096, ksz=7, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 967.4268ms, avg: 0.9674ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 597.6176ms, avg: 0.5976ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=9, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 358.2425ms, avg: 0.3582ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 289.5613ms, avg: 0.2896ms
                                        H=4096, W=4096, ksz=9, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 954.5465ms, avg: 0.9545ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 604.5487ms, avg: 0.6045ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=15, ch=1
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 449.8317ms, avg: 0.4498ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 391.8498ms, avg: 0.3918ms
                                        H=4096, W=4096, ksz=15, ch=3
                        out_f32_blur_sep: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 988.2481ms, avg: 0.9882ms
                         out_u8_blur_sep: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 816.4957ms, avg: 0.8165ms
```

## FAQ

### 为什么滑动窗口 (u8_split_sw) 版本的比其他版本慢很多？

1. 严重的并行度不足：只能并行处理 H+W 个任务，而 GPU 设计用来处理数万个并行任务
2. 强制串行化：滑动窗口算法要求按顺序处理，每个线程处理一整行/列，无法充分利用 GPU 的并行性
3. GPU资源浪费：大量的计算单元处于空闲状态

这是一个典型的"算法理论优秀但不适合GPU架构"的例子。在 CPU 上滑动窗口可能更有优势，但在 GPU 上，简单的并行算法往往表现更好，因为它们能更好地利用 GPU 的大规模并行能力。

### 为什么分离 (u8_split) 版本比其他版本快？

1. 算法优势：分离卷积将 $O({ksz}^2)$ 复杂度降为 $O(ksz)$
2. 适合 GPU 架构：保持了全并行性，每个线程处理一个像素
3. 内存访问友好：横向滤波是连续访问，纵向滤波计算量小
4. 实现简洁：避免了复杂的优化带来的额外开销

在 GPU 上，算法复杂度的降低往往比内存访问优化更重要。分离卷积是一个完美的例子，通过数学分解实现了显著的性能提升。

### 为什么 out_u8_shared 比 out_u8_split 慢很多？

1. 算法复杂度碾压：O(ksz²) vs O(ksz×2)，这是决定性因素
2. 现代GPU架构：全局内存已经足够快，共享内存优势不明显
3. 实现复杂性：共享内存版本的管理开销抵消了访问速度优势
