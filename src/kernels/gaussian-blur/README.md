# GaussianBlur

## 介绍

包含以下内容：

- [x] gaussian_blur_kernel (基础版本，支持 float/uint8 与 float/double 精度)
- [x] gaussian_blur_sep (行列分离版本)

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
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 16.3572ms, avg: 0.0164ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 77.0810ms, avg: 0.0771ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 27.3292ms, avg: 0.0273ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 65.5072ms, avg: 0.0655ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 14.6418ms, avg: 0.0146ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 72.2995ms, avg: 0.0723ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 23.2682ms, avg: 0.0233ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 59.8435ms, avg: 0.0598ms
                                        H=1024, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 38.4283ms, avg: 0.0384ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 225.7030ms, avg: 0.2257ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 64.1494ms, avg: 0.0641ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 183.8670ms, avg: 0.1839ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 35.1989ms, avg: 0.0352ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 213.6009ms, avg: 0.2136ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 46.0541ms, avg: 0.0461ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 171.8769ms, avg: 0.1719ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 40.5555ms, avg: 0.0406ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 271.5321ms, avg: 0.2715ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 27.0042ms, avg: 0.0270ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 95.4945ms, avg: 0.0955ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 39.4909ms, avg: 0.0395ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 264.5206ms, avg: 0.2645ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 23.0448ms, avg: 0.0230ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 89.5581ms, avg: 0.0896ms
                                        H=1024, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 114.2468ms, avg: 0.1142ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 803.4785ms, avg: 0.8035ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 90.6267ms, avg: 0.0906ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 273.4601ms, avg: 0.2735ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 114.7277ms, avg: 0.1147ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 568.2058ms, avg: 0.5682ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 77.4047ms, avg: 0.0774ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 261.5461ms, avg: 0.2615ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 56.4592ms, avg: 0.0565ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 375.1690ms, avg: 0.3752ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 33.7164ms, avg: 0.0337ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 127.5809ms, avg: 0.1276ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 55.6095ms, avg: 0.0556ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 367.6558ms, avg: 0.3677ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 30.7510ms, avg: 0.0308ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 119.3128ms, avg: 0.1193ms
                                        H=1024, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 168.0396ms, avg: 0.1680ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 1111.2716ms, avg: 1.1113ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 135.0088ms, avg: 0.1350ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.0861626e-07, iters: 1000, time: 362.4954ms, avg: 0.3625ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 166.9102ms, avg: 0.1669ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 1100.2338ms, avg: 1.1002ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 122.8132ms, avg: 0.1228ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 349.8423ms, avg: 0.3498ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 101.4903ms, avg: 0.1015ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 745.0953ms, avg: 0.7451ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 34.6174ms, avg: 0.0346ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 156.6920ms, avg: 0.1567ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 104.1236ms, avg: 0.1041ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 738.3456ms, avg: 0.7383ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 31.1816ms, avg: 0.0312ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 149.3845ms, avg: 0.1494ms
                                        H=1024, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 311.0249ms, avg: 0.3110ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4901161e-07, iters: 1000, time: 2241.6008ms, avg: 2.2416ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 170.5444ms, avg: 0.1705ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 454.0446ms, avg: 0.4540ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 316.2878ms, avg: 0.3163ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 1823.7231ms, avg: 1.8237ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 165.7641ms, avg: 0.1658ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 441.9439ms, avg: 0.4419ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.874302e-07, iters: 1000, time: 231.3061ms, avg: 0.2313ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1688.8816ms, avg: 1.6889ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 53.1862ms, avg: 0.0532ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 246.9151ms, avg: 0.2469ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 244.6048ms, avg: 0.2446ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1680.0330ms, avg: 1.6800ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 49.4640ms, avg: 0.0495ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 239.7096ms, avg: 0.2397ms
                                        H=1024, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.874302e-07, iters: 1000, time: 748.2097ms, avg: 0.7482ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 5051.3353ms, avg: 5.0513ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 268.6591ms, avg: 0.2687ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 722.5080ms, avg: 0.7225ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.7%, 1e-3: 16.7%, 1e-6: 16.7%, max_diff: 1.0, iters: 1000, time: 746.6104ms, avg: 0.7466ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.7%, 1e-3: 16.7%, 1e-6: 16.7%, max_diff: 1.0, iters: 1000, time: 5040.1533ms, avg: 5.0402ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.7%, 1e-3: 16.7%, 1e-6: 16.7%, max_diff: 1.0, iters: 1000, time: 265.8412ms, avg: 0.2658ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.7%, 1e-3: 16.7%, 1e-6: 16.7%, max_diff: 1.0, iters: 1000, time: 710.0952ms, avg: 0.7101ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 31.2681ms, avg: 0.0313ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 153.7659ms, avg: 0.1538ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 51.2867ms, avg: 0.0513ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 126.6065ms, avg: 0.1266ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 27.7278ms, avg: 0.0277ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 143.6348ms, avg: 0.1436ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 47.7142ms, avg: 0.0477ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 117.5225ms, avg: 0.1175ms
                                        H=1024, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 78.1612ms, avg: 0.0782ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 451.3667ms, avg: 0.4514ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 123.2908ms, avg: 0.1233ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 364.7995ms, avg: 0.3648ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 74.9083ms, avg: 0.0749ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 424.6767ms, avg: 0.4247ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 94.7094ms, avg: 0.0947ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 338.5944ms, avg: 0.3386ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 81.9330ms, avg: 0.0819ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 537.3752ms, avg: 0.5374ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 50.9307ms, avg: 0.0509ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 184.9804ms, avg: 0.1850ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 80.6732ms, avg: 0.0807ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 527.1645ms, avg: 0.5272ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 46.8969ms, avg: 0.0469ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 175.8723ms, avg: 0.1759ms
                                        H=1024, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 228.1945ms, avg: 0.2282ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1603.8167ms, avg: 1.6038ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 180.0406ms, avg: 0.1800ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 540.9787ms, avg: 0.5410ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 229.3646ms, avg: 0.2294ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 1133.5676ms, avg: 1.1336ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 154.2258ms, avg: 0.1542ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 517.7331ms, avg: 0.5177ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 115.8059ms, avg: 0.1158ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 743.6833ms, avg: 0.7437ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 66.8099ms, avg: 0.0668ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 244.0994ms, avg: 0.2441ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 114.1462ms, avg: 0.1141ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 732.9783ms, avg: 0.7330ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 63.5228ms, avg: 0.0635ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 235.2264ms, avg: 0.2352ms
                                        H=1024, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 334.8272ms, avg: 0.3348ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 2219.5823ms, avg: 2.2196ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 261.5948ms, avg: 0.2616ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 718.8125ms, avg: 0.7188ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 335.6853ms, avg: 0.3357ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 2197.4978ms, avg: 2.1975ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 232.7156ms, avg: 0.2327ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 694.3860ms, avg: 0.6944ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 200.9830ms, avg: 0.2010ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 1485.2066ms, avg: 1.4852ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 68.0733ms, avg: 0.0681ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 303.4468ms, avg: 0.3034ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 212.2927ms, avg: 0.2123ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 1474.4039ms, avg: 1.4744ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 65.5525ms, avg: 0.0656ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 294.6014ms, avg: 0.2946ms
                                        H=1024, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 618.8967ms, avg: 0.6189ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 4445.6999ms, avg: 4.4457ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 334.5032ms, avg: 0.3345ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 895.8011ms, avg: 0.8958ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 624.0201ms, avg: 0.6240ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 3617.1503ms, avg: 3.6172ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 324.9176ms, avg: 0.3249ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 871.9282ms, avg: 0.8719ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.874302e-07, iters: 1000, time: 462.7795ms, avg: 0.4628ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.0430813e-07, iters: 1000, time: 3347.4169ms, avg: 3.3474ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 103.9956ms, avg: 0.1040ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 481.8680ms, avg: 0.4819ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 487.5550ms, avg: 0.4876ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 3332.0205ms, avg: 3.3320ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 100.4658ms, avg: 0.1005ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 472.4779ms, avg: 0.4725ms
                                        H=1024, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 1482.4522ms, avg: 1.4825ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 10022.7318ms, avg: 10.0227ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 524.5152ms, avg: 0.5245ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1428.3185ms, avg: 1.4283ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1481.0550ms, avg: 1.4811ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 10001.0717ms, avg: 10.0011ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 516.6097ms, avg: 0.5166ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1404.3887ms, avg: 1.4044ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 30.9362ms, avg: 0.0309ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 152.0979ms, avg: 0.1521ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 50.7982ms, avg: 0.0508ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 125.4377ms, avg: 0.1254ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 27.7703ms, avg: 0.0278ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 142.5948ms, avg: 0.1426ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 46.9956ms, avg: 0.0470ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 116.5323ms, avg: 0.1165ms
                                        H=2048, W=1024, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 76.8600ms, avg: 0.0769ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 448.0252ms, avg: 0.4480ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 123.5266ms, avg: 0.1235ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 362.1540ms, avg: 0.3622ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 76.1948ms, avg: 0.0762ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 424.6492ms, avg: 0.4246ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 93.2934ms, avg: 0.0933ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 338.6595ms, avg: 0.3387ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 81.3732ms, avg: 0.0814ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 537.3664ms, avg: 0.5374ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 50.5085ms, avg: 0.0505ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 184.9949ms, avg: 0.1850ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 80.0388ms, avg: 0.0800ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 527.0462ms, avg: 0.5270ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 47.4937ms, avg: 0.0475ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 176.0440ms, avg: 0.1760ms
                                        H=2048, W=1024, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 226.9132ms, avg: 0.2269ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1603.5547ms, avg: 1.6036ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 181.0534ms, avg: 0.1811ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 540.9546ms, avg: 0.5410ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 227.6618ms, avg: 0.2277ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 1133.9328ms, avg: 1.1339ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 154.6886ms, avg: 0.1547ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 517.7705ms, avg: 0.5178ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 115.4583ms, avg: 0.1155ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 744.1506ms, avg: 0.7442ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 66.5145ms, avg: 0.0665ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 243.7930ms, avg: 0.2438ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 116.6196ms, avg: 0.1166ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 732.9373ms, avg: 0.7329ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 63.9784ms, avg: 0.0640ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 234.9906ms, avg: 0.2350ms
                                        H=2048, W=1024, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 333.3261ms, avg: 0.3333ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 2220.0196ms, avg: 2.2200ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 264.9858ms, avg: 0.2650ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 718.5225ms, avg: 0.7185ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 334.7821ms, avg: 0.3348ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 2197.6650ms, avg: 2.1977ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 238.3034ms, avg: 0.2383ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 694.4354ms, avg: 0.6944ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 202.5759ms, avg: 0.2026ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4901161e-07, iters: 1000, time: 1484.7383ms, avg: 1.4847ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 67.5836ms, avg: 0.0676ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 304.4198ms, avg: 0.3044ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 211.2916ms, avg: 0.2113ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 1474.4325ms, avg: 1.4744ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 65.0663ms, avg: 0.0651ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 294.5304ms, avg: 0.2945ms
                                        H=2048, W=1024, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 619.8475ms, avg: 0.6198ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 4445.5187ms, avg: 4.4455ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 336.7710ms, avg: 0.3368ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 896.0040ms, avg: 0.8960ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 623.9221ms, avg: 0.6239ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 3617.0416ms, avg: 3.6170ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 328.7020ms, avg: 0.3287ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.6%, 1e-3: 11.6%, 1e-6: 11.6%, max_diff: 1.0, iters: 1000, time: 872.0067ms, avg: 0.8720ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 461.3917ms, avg: 0.4614ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 3347.0094ms, avg: 3.3470ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 104.4888ms, avg: 0.1045ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 481.7810ms, avg: 0.4818ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 485.6510ms, avg: 0.4857ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 3332.2403ms, avg: 3.3322ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 102.9024ms, avg: 0.1029ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 472.5130ms, avg: 0.4725ms
                                        H=2048, W=1024, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.066395e-07, iters: 1000, time: 1488.5538ms, avg: 1.4886ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4901161e-07, iters: 1000, time: 10099.3428ms, avg: 10.0993ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 528.2650ms, avg: 0.5283ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1439.3506ms, avg: 1.4394ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1482.4450ms, avg: 1.4824ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 10076.6940ms, avg: 10.0767ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 521.6765ms, avg: 0.5217ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1404.1355ms, avg: 1.4041ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 63.3888ms, avg: 0.0634ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 300.1626ms, avg: 0.3002ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 100.4505ms, avg: 0.1005ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 243.3801ms, avg: 0.2434ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 57.8048ms, avg: 0.0578ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 283.2134ms, avg: 0.2832ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 93.4687ms, avg: 0.0935ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 228.2536ms, avg: 0.2283ms
                                        H=2048, W=2048, ksz=(3, 3), sigma=[0.8, 0.8], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 158.0396ms, avg: 0.1580ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 893.0216ms, avg: 0.8930ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 241.0970ms, avg: 0.2411ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 718.6050ms, avg: 0.7186ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 152.9598ms, avg: 0.1530ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 846.6766ms, avg: 0.8467ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 191.6151ms, avg: 0.1916ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 10.2%, 1e-3: 10.2%, 1e-6: 10.2%, max_diff: 1.0, iters: 1000, time: 671.8998ms, avg: 0.6719ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 161.7897ms, avg: 0.1618ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1070.4341ms, avg: 1.0704ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 99.6354ms, avg: 0.0996ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 362.5700ms, avg: 0.3626ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 163.9106ms, avg: 0.1639ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 1052.5634ms, avg: 1.0526ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 92.9174ms, avg: 0.0929ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 346.6377ms, avg: 0.3466ms
                                        H=2048, W=2048, ksz=(5, 5), sigma=[1.1, 1.1], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-07, iters: 1000, time: 452.2691ms, avg: 0.4523ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 3203.2652ms, avg: 3.2033ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 358.4089ms, avg: 0.3584ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1076.0972ms, avg: 1.0761ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 458.6539ms, avg: 0.4587ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 2263.7084ms, avg: 2.2637ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 309.1393ms, avg: 0.3091ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 14.8%, 1e-3: 14.8%, 1e-6: 14.8%, max_diff: 1.0, iters: 1000, time: 1030.1964ms, avg: 1.0302ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 232.4009ms, avg: 0.2324ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 1483.4836ms, avg: 1.4835ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 132.6149ms, avg: 0.1326ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 480.6113ms, avg: 0.4806ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 231.6048ms, avg: 0.2316ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 1464.0956ms, avg: 1.4641ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 126.5273ms, avg: 0.1265ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 465.1041ms, avg: 0.4651ms
                                        H=2048, W=2048, ksz=(7, 7), sigma=[1.4, 1.4], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 665.4720ms, avg: 0.6655ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 4435.7650ms, avg: 4.4358ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 506.9296ms, avg: 0.5069ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1433.4097ms, avg: 1.4334ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 676.1680ms, avg: 0.6762ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 4391.3746ms, avg: 4.3914ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 456.7218ms, avg: 0.4567ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 13.7%, 1e-3: 13.7%, 1e-6: 13.7%, max_diff: 1.0, iters: 1000, time: 1383.3635ms, avg: 1.3834ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 403.0421ms, avg: 0.4030ms
            out_f32_gaussian_blur_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 2966.0864ms, avg: 2.9661ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 133.4901ms, avg: 0.1335ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 599.4637ms, avg: 0.5995ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 419.6894ms, avg: 0.4197ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 2968.7209ms, avg: 2.9687ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 127.9030ms, avg: 0.1279ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 584.0220ms, avg: 0.5840ms
                                        H=2048, W=2048, ksz=(9, 9), sigma=[1.7, 1.7], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 1255.8043ms, avg: 1.2558ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 8953.7518ms, avg: 8.9538ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 669.9474ms, avg: 0.6699ms
        out_f32_gaussian_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 1799.1941ms, avg: 1.7992ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 1252.2025ms, avg: 1.2522ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 7229.5532ms, avg: 7.2296ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 651.2358ms, avg: 0.6512ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 11.5%, 1e-3: 11.5%, 1e-6: 11.5%, max_diff: 1.0, iters: 1000, time: 1738.2829ms, avg: 1.7383ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=1
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.4703484e-07, iters: 1000, time: 923.6493ms, avg: 0.9236ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 6740.2916ms, avg: 6.7403ms
         out_f32_gaussian_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 207.7672ms, avg: 0.2078ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 962.5041ms, avg: 0.9625ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 971.2422ms, avg: 0.9712ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 6711.9114ms, avg: 6.7119ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 201.3776ms, avg: 0.2014ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 946.9736ms, avg: 0.9470ms
                                        H=2048, W=2048, ksz=(15, 15), sigma=[2.5999999999999996, 2.5999999999999996], ch=3
             out_f32_gaussian_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.364418e-07, iters: 1000, time: 2977.0198ms, avg: 2.9770ms
            out_f32_gaussian_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 20189.9149ms, avg: 20.1899ms
         out_f32_gaussian_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.4901161e-07, iters: 1000, time: 1050.5359ms, avg: 1.0505ms
        out_f32_gaussian_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 2871.7246ms, avg: 2.8717ms
              out_u8_gaussian_blur_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 2964.0601ms, avg: 2.9641ms
             out_u8_gaussian_blur_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 19994.9260ms, avg: 19.9949ms
          out_u8_gaussian_blur_sep_float: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 1036.1395ms, avg: 1.0361ms
         out_u8_gaussian_blur_sep_double: passed: 1e0, 1e-1: 16.6%, 1e-3: 16.6%, 1e-6: 16.6%, max_diff: 1.0, iters: 1000, time: 2801.5192ms, avg: 2.8015ms
```
