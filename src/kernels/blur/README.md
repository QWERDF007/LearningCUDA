# Blur

## 介绍

包含以下内容：
- [x] blur_u8_kernel
- [x] blur_u8_nb_kernel (无分支版本)
- [x] blur_u8_kernel_shared (共享内存版本)
- [x] blur_u8_h_kernel + blur_u8_v_kernel (分离横向/纵向版本)
- [x] blur_u8_h_shared + blur_u8_v_shared (分离横向/纵向，共享内存版本)
- [x] blur_u8_v_shared_column (分离纵向，特殊网格版本)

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
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 47.3964ms, avg: 0.0474ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 110.1975ms, avg: 0.1102ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 26.1416ms, avg: 0.0261ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 47.2374ms, avg: 0.0472ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.9277ms, avg: 0.0429ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 105.6676ms, avg: 0.1057ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.7411ms, avg: 0.0427ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.3610ms, avg: 0.0194ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 46.9971ms, avg: 0.0470ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 18.6317ms, avg: 0.0186ms
                                        H=1024, W=1024, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 128.7673ms, avg: 0.1288ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 316.7586ms, avg: 0.3168ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 63.7372ms, avg: 0.0637ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 150.7318ms, avg: 0.1507ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 115.2251ms, avg: 0.1152ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 304.5731ms, avg: 0.3046ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 115.1049ms, avg: 0.1151ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 47.4117ms, avg: 0.0474ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 131.7813ms, avg: 0.1318ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 47.1573ms, avg: 0.0472ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 50.4150ms, avg: 0.0504ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 301.1301ms, avg: 0.3011ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 26.0592ms, avg: 0.0261ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 71.1520ms, avg: 0.0712ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 44.2533ms, avg: 0.0443ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 295.6707ms, avg: 0.2957ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 43.9906ms, avg: 0.0440ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.0719ms, avg: 0.0211ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 70.6620ms, avg: 0.0707ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.4473ms, avg: 0.0204ms
                                        H=1024, W=1024, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 141.2671ms, avg: 0.1413ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 891.3646ms, avg: 0.8914ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 88.9244ms, avg: 0.0889ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 258.3392ms, avg: 0.2583ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 124.8004ms, avg: 0.1248ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 886.0397ms, avg: 0.8860ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 122.2446ms, avg: 0.1222ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.0138ms, avg: 0.0730ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 240.7711ms, avg: 0.2408ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 72.2997ms, avg: 0.0723ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.0861626e-07, iters: 1000, time: 52.5434ms, avg: 0.0525ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 406.8170ms, avg: 0.4068ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 30.4627ms, avg: 0.0305ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 94.7802ms, avg: 0.0948ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 47.0135ms, avg: 0.0470ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 403.5592ms, avg: 0.4036ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 46.0060ms, avg: 0.0460ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.8644ms, avg: 0.0289ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 93.2362ms, avg: 0.0932ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 26.2752ms, avg: 0.0263ms
                                        H=1024, W=1024, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 160.3968ms, avg: 0.1604ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1205.8833ms, avg: 1.2059ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 131.7351ms, avg: 0.1317ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 352.6390ms, avg: 0.3526ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 145.2491ms, avg: 0.1452ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1194.3710ms, avg: 1.1944ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.3073ms, avg: 0.1353ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 117.4891ms, avg: 0.1175ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 337.7042ms, avg: 0.3377ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 117.2478ms, avg: 0.1172ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.0861626e-07, iters: 1000, time: 79.2375ms, avg: 0.0792ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 777.8642ms, avg: 0.7779ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 31.5564ms, avg: 0.0316ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 117.5625ms, avg: 0.1176ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.9425ms, avg: 0.0799ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 772.8157ms, avg: 0.7728ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 75.9616ms, avg: 0.0760ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.2347ms, avg: 0.0322ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 115.7463ms, avg: 0.1157ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 29.9838ms, avg: 0.0300ms
                                        H=1024, W=1024, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 258.9798ms, avg: 0.2590ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2320.0266ms, avg: 2.3200ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 163.8923ms, avg: 0.1639ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 448.8926ms, avg: 0.4489ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 268.2638ms, avg: 0.2683ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2307.0257ms, avg: 2.3070ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 253.9170ms, avg: 0.2539ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.6539ms, avg: 0.1527ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 433.5678ms, avg: 0.4336ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 155.8406ms, avg: 0.1558ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 179.1601ms, avg: 0.1792ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1703.7170ms, avg: 1.7037ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 48.0828ms, avg: 0.0481ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 184.6302ms, avg: 0.1846ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 182.7524ms, avg: 0.1828ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1698.7183ms, avg: 1.6987ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 172.5903ms, avg: 0.1726ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 49.3391ms, avg: 0.0493ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 183.1903ms, avg: 0.1832ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 44.9476ms, avg: 0.0449ms
                                        H=1024, W=1024, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.5331974e-07, iters: 1000, time: 606.7195ms, avg: 0.6067ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5104.6340ms, avg: 5.1046ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 252.7981ms, avg: 0.2528ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 737.3912ms, avg: 0.7374ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 620.5850ms, avg: 0.6206ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5089.9196ms, avg: 5.0899ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 588.7890ms, avg: 0.5888ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 245.1234ms, avg: 0.2451ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 721.4892ms, avg: 0.7215ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 246.2242ms, avg: 0.2462ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 92.3915ms, avg: 0.0924ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 219.5327ms, avg: 0.2195ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 47.8356ms, avg: 0.0478ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 90.0166ms, avg: 0.0900ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 83.8749ms, avg: 0.0839ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 210.9385ms, avg: 0.2109ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 83.7920ms, avg: 0.0838ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.4192ms, avg: 0.0424ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 90.4071ms, avg: 0.0904ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40.8099ms, avg: 0.0408ms
                                        H=1024, W=2048, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 254.3128ms, avg: 0.2543ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 635.8685ms, avg: 0.6359ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 122.9563ms, avg: 0.1230ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 297.6363ms, avg: 0.2976ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 230.0096ms, avg: 0.2300ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 612.0915ms, avg: 0.6121ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 229.6536ms, avg: 0.2297ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 95.3276ms, avg: 0.0953ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 254.4796ms, avg: 0.2545ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 95.3352ms, avg: 0.0953ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 97.8777ms, avg: 0.0979ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 603.1528ms, avg: 0.6032ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 48.9049ms, avg: 0.0489ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 134.7446ms, avg: 0.1347ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 86.8855ms, avg: 0.0869ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 593.2667ms, avg: 0.5933ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 86.1061ms, avg: 0.0861ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 43.9909ms, avg: 0.0440ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 134.9642ms, avg: 0.1350ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.7099ms, avg: 0.0417ms
                                        H=1024, W=2048, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 282.4802ms, avg: 0.2825ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1793.0732ms, avg: 1.7931ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 176.0719ms, avg: 0.1761ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 510.7341ms, avg: 0.5107ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 250.8633ms, avg: 0.2509ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1783.0861ms, avg: 1.7831ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 245.7769ms, avg: 0.2458ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 144.7868ms, avg: 0.1448ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 473.2852ms, avg: 0.4733ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 145.0086ms, avg: 0.1450ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.0861626e-07, iters: 1000, time: 105.9997ms, avg: 0.1060ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 814.9123ms, avg: 0.8149ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 58.3694ms, avg: 0.0584ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 181.4342ms, avg: 0.1814ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 95.6862ms, avg: 0.0957ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 805.9180ms, avg: 0.8059ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 92.8791ms, avg: 0.0929ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.8180ms, avg: 0.0568ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 180.9909ms, avg: 0.1810ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 53.5855ms, avg: 0.0536ms
                                        H=1024, W=2048, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 318.4314ms, avg: 0.3184ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 2426.7461ms, avg: 2.4267ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 263.2053ms, avg: 0.2632ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 702.4410ms, avg: 0.7024ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 290.5014ms, avg: 0.2905ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2401.8898ms, avg: 2.4019ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 275.1129ms, avg: 0.2751ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 233.3002ms, avg: 0.2333ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 671.5295ms, avg: 0.6715ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 234.9987ms, avg: 0.2350ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 160.5890ms, avg: 0.1606ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1562.7398ms, avg: 1.5627ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 63.2410ms, avg: 0.0632ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 226.3756ms, avg: 0.2264ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 161.6735ms, avg: 0.1617ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1552.7256ms, avg: 1.5527ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.1676ms, avg: 0.1522ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 60.7302ms, avg: 0.0607ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 225.7648ms, avg: 0.2258ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 59.3500ms, avg: 0.0594ms
                                        H=1024, W=2048, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 520.9191ms, avg: 0.5209ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4670.5480ms, avg: 4.6705ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 324.9240ms, avg: 0.3249ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 894.7251ms, avg: 0.8947ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 536.7875ms, avg: 0.5368ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4646.0433ms, avg: 4.6460ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 510.2105ms, avg: 0.5102ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 301.7395ms, avg: 0.3017ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 862.0019ms, avg: 0.8620ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 309.5472ms, avg: 0.3095ms
-------------------------------------------------------------------------------------
                                        H=1024, W=2048, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.1606684e-07, iters: 1000, time: 357.9586ms, avg: 0.3580ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3429.1558ms, avg: 3.4292ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 94.0402ms, avg: 0.0940ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 361.8331ms, avg: 0.3618ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 365.1302ms, avg: 0.3651ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3418.6435ms, avg: 3.4186ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 344.9817ms, avg: 0.3450ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 93.2157ms, avg: 0.0932ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 361.5625ms, avg: 0.3616ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 92.6931ms, avg: 0.0927ms
                                        H=1024, W=2048, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.2351742e-07, iters: 1000, time: 1219.2087ms, avg: 1.2192ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10280.8485ms, avg: 10.2808ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 493.2039ms, avg: 0.4932ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1463.2418ms, avg: 1.4632ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1243.3169ms, avg: 1.2433ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10252.9526ms, avg: 10.2530ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1179.1213ms, avg: 1.1791ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 474.2100ms, avg: 0.4742ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1433.9163ms, avg: 1.4339ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 480.5624ms, avg: 0.4806ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 183.2290ms, avg: 0.1832ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 439.7540ms, avg: 0.4398ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 92.4814ms, avg: 0.0925ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 176.9886ms, avg: 0.1770ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 166.9862ms, avg: 0.1670ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 423.3234ms, avg: 0.4233ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 166.8036ms, avg: 0.1668ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.0899ms, avg: 0.0821ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 174.0353ms, avg: 0.1740ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.1920ms, avg: 0.0782ms
                                        H=1024, W=4096, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 509.3238ms, avg: 0.5093ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1269.0504ms, avg: 1.2691ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 241.1976ms, avg: 0.2412ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 591.2507ms, avg: 0.5913ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 457.1624ms, avg: 0.4572ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1221.1428ms, avg: 1.2211ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 456.6259ms, avg: 0.4566ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 193.5165ms, avg: 0.1935ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 496.2709ms, avg: 0.4963ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 193.4769ms, avg: 0.1935ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 192.6579ms, avg: 0.1927ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1202.9796ms, avg: 1.2030ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 95.3031ms, avg: 0.0953ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 261.5407ms, avg: 0.2615ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 173.6448ms, avg: 0.1736ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1183.6278ms, avg: 1.1836ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 171.1059ms, avg: 0.1711ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 86.0519ms, avg: 0.0861ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 259.8596ms, avg: 0.2599ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1710ms, avg: 0.0822ms
                                        H=1024, W=4096, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 562.2687ms, avg: 0.5623ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3582.7079ms, avg: 3.5827ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 353.2567ms, avg: 0.3533ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1016.8090ms, avg: 1.0168ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 497.4174ms, avg: 0.4974ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3534.8790ms, avg: 3.5349ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 487.8778ms, avg: 0.4879ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 292.9757ms, avg: 0.2930ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 927.3160ms, avg: 0.9273ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 298.5861ms, avg: 0.2986ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.0861626e-07, iters: 1000, time: 211.5231ms, avg: 0.2115ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1625.5713ms, avg: 1.6256ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 115.7856ms, avg: 0.1158ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 354.9423ms, avg: 0.3549ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 190.8300ms, avg: 0.1908ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1606.9531ms, avg: 1.6070ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 185.5106ms, avg: 0.1855ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 109.3969ms, avg: 0.1094ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 352.8864ms, avg: 0.3529ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 104.5275ms, avg: 0.1045ms
                                        H=1024, W=4096, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 634.9726ms, avg: 0.6350ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 4812.6562ms, avg: 4.8127ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 521.3029ms, avg: 0.5213ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1393.3151ms, avg: 1.3933ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 574.4891ms, avg: 0.5745ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4762.9583ms, avg: 4.7630ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 545.2838ms, avg: 0.5453ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 461.0894ms, avg: 0.4611ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1331.6729ms, avg: 1.3317ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 463.2363ms, avg: 0.4632ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 318.5496ms, avg: 0.3185ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3122.0026ms, avg: 3.1220ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 124.1996ms, avg: 0.1242ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 443.6345ms, avg: 0.4436ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 320.2977ms, avg: 0.3203ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3100.9119ms, avg: 3.1009ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 304.7452ms, avg: 0.3047ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 118.1455ms, avg: 0.1181ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 444.1903ms, avg: 0.4442ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 115.8569ms, avg: 0.1159ms
                                        H=1024, W=4096, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1044.9865ms, avg: 1.0450ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9266.2890ms, avg: 9.2663ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 640.4026ms, avg: 0.6404ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1778.0108ms, avg: 1.7780ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1062.0081ms, avg: 1.0620ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9287.1218ms, avg: 9.2871ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1014.1220ms, avg: 1.0141ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 596.1657ms, avg: 0.5962ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1708.4484ms, avg: 1.7084ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 610.4233ms, avg: 0.6104ms
-------------------------------------------------------------------------------------
                                        H=1024, W=4096, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 712.5928ms, avg: 0.7126ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6852.7985ms, avg: 6.8528ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 185.6732ms, avg: 0.1857ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 715.5776ms, avg: 0.7156ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 728.9319ms, avg: 0.7289ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6833.5404ms, avg: 6.8335ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 688.0836ms, avg: 0.6881ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 178.5285ms, avg: 0.1785ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 715.3373ms, avg: 0.7153ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 178.0257ms, avg: 0.1780ms
                                        H=1024, W=4096, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 2427.9969ms, avg: 2.4280ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20554.1427ms, avg: 20.5541ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 983.2604ms, avg: 0.9833ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 2920.7299ms, avg: 2.9207ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2481.3869ms, avg: 2.4814ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20498.7950ms, avg: 20.4988ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2352.3774ms, avg: 2.3524ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 947.8557ms, avg: 0.9479ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2867.1601ms, avg: 2.8672ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 957.8238ms, avg: 0.9578ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 93.0920ms, avg: 0.0931ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 221.1707ms, avg: 0.2212ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 47.7846ms, avg: 0.0478ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 90.3678ms, avg: 0.0904ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 84.4955ms, avg: 0.0845ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 212.4910ms, avg: 0.2125ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 84.4080ms, avg: 0.0844ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.3057ms, avg: 0.0423ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 90.7011ms, avg: 0.0907ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.1096ms, avg: 0.0411ms
                                        H=2048, W=1024, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 258.2364ms, avg: 0.2582ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 640.9221ms, avg: 0.6409ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 122.9942ms, avg: 0.1230ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 300.8399ms, avg: 0.3008ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 231.7169ms, avg: 0.2317ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 616.3187ms, avg: 0.6163ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 231.3559ms, avg: 0.2314ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 95.9978ms, avg: 0.0960ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 256.5928ms, avg: 0.2566ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 94.9953ms, avg: 0.0950ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 97.4739ms, avg: 0.0975ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 607.6307ms, avg: 0.6076ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 48.4898ms, avg: 0.0485ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 135.2329ms, avg: 0.1352ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 87.3373ms, avg: 0.0873ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 597.6326ms, avg: 0.5976ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 86.3640ms, avg: 0.0864ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 44.3420ms, avg: 0.0443ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.3395ms, avg: 0.1353ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.9822ms, avg: 0.0420ms
                                        H=2048, W=1024, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 282.0661ms, avg: 0.2821ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1806.8883ms, avg: 1.8069ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 177.6822ms, avg: 0.1777ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 515.2123ms, avg: 0.5152ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 249.6588ms, avg: 0.2497ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1782.6474ms, avg: 1.7826ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 245.1982ms, avg: 0.2452ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 145.3817ms, avg: 0.1454ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 472.6887ms, avg: 0.4727ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 146.5456ms, avg: 0.1465ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 105.2690ms, avg: 0.1053ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 814.4023ms, avg: 0.8144ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 58.8450ms, avg: 0.0588ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 181.8607ms, avg: 0.1819ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 95.1712ms, avg: 0.0952ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 806.3402ms, avg: 0.8063ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 92.6106ms, avg: 0.0926ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.8206ms, avg: 0.0568ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 180.1670ms, avg: 0.1802ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 53.9417ms, avg: 0.0539ms
                                        H=2048, W=1024, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 319.5775ms, avg: 0.3196ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 2426.3978ms, avg: 2.4264ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 263.9570ms, avg: 0.2640ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 702.9166ms, avg: 0.7029ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 289.5157ms, avg: 0.2895ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2401.8471ms, avg: 2.4018ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 275.2559ms, avg: 0.2753ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 234.9024ms, avg: 0.2349ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 671.9413ms, avg: 0.6719ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 235.6200ms, avg: 0.2356ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 159.9185ms, avg: 0.1599ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1562.4645ms, avg: 1.5625ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 63.2951ms, avg: 0.0633ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 226.5134ms, avg: 0.2265ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 158.5989ms, avg: 0.1586ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1552.1526ms, avg: 1.5522ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 151.9785ms, avg: 0.1520ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.1196ms, avg: 0.0611ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 226.0809ms, avg: 0.2261ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 59.5891ms, avg: 0.0596ms
                                        H=2048, W=1024, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 520.9796ms, avg: 0.5210ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4670.0311ms, avg: 4.6700ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 326.3650ms, avg: 0.3264ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 897.2032ms, avg: 0.8972ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 537.9698ms, avg: 0.5380ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4645.3888ms, avg: 4.6454ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 509.7277ms, avg: 0.5097ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 303.5758ms, avg: 0.3036ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 863.5774ms, avg: 0.8636ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 310.5712ms, avg: 0.3106ms
-------------------------------------------------------------------------------------
                                        H=2048, W=1024, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.0861626e-07, iters: 1000, time: 357.7781ms, avg: 0.3578ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3428.5254ms, avg: 3.4285ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 94.7416ms, avg: 0.0947ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 361.8343ms, avg: 0.3618ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 366.9181ms, avg: 0.3669ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3418.4501ms, avg: 3.4185ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 345.0432ms, avg: 0.3450ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 93.6704ms, avg: 0.0937ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 361.3658ms, avg: 0.3614ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 92.7839ms, avg: 0.0928ms
                                        H=2048, W=1024, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 1215.1501ms, avg: 1.2152ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10279.7976ms, avg: 10.2798ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 497.8766ms, avg: 0.4979ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1476.0246ms, avg: 1.4760ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1240.3121ms, avg: 1.2403ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10252.1682ms, avg: 10.2522ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1180.6922ms, avg: 1.1807ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 483.1748ms, avg: 0.4832ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1443.8705ms, avg: 1.4439ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 486.8462ms, avg: 0.4868ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 183.1808ms, avg: 0.1832ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 439.6672ms, avg: 0.4397ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 92.5796ms, avg: 0.0926ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 176.6202ms, avg: 0.1766ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 166.9507ms, avg: 0.1670ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 423.3212ms, avg: 0.4233ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 166.8093ms, avg: 0.1668ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.4314ms, avg: 0.0814ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 173.9173ms, avg: 0.1739ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.4264ms, avg: 0.0784ms
                                        H=2048, W=2048, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 509.2256ms, avg: 0.5092ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1278.8649ms, avg: 1.2789ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 240.9871ms, avg: 0.2410ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 593.4384ms, avg: 0.5934ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 460.5644ms, avg: 0.4606ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1230.2315ms, avg: 1.2302ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 460.0527ms, avg: 0.4601ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 190.9361ms, avg: 0.1909ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 500.9484ms, avg: 0.5009ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 191.6640ms, avg: 0.1917ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 193.8481ms, avg: 0.1938ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1212.4627ms, avg: 1.2125ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 95.5415ms, avg: 0.0955ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 263.9859ms, avg: 0.2640ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 173.8334ms, avg: 0.1738ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1192.3306ms, avg: 1.1923ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 172.1141ms, avg: 0.1721ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 85.5336ms, avg: 0.0855ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 261.3008ms, avg: 0.2613ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.6709ms, avg: 0.0827ms
                                        H=2048, W=2048, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 562.3024ms, avg: 0.5623ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3609.9663ms, avg: 3.6100ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 352.8914ms, avg: 0.3529ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1025.2209ms, avg: 1.0252ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 496.9327ms, avg: 0.4969ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3562.0115ms, avg: 3.5620ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 488.1771ms, avg: 0.4882ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 289.6845ms, avg: 0.2897ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 932.6227ms, avg: 0.9326ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 293.6196ms, avg: 0.2936ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 208.4951ms, avg: 0.2085ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1625.4399ms, avg: 1.6254ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 115.1385ms, avg: 0.1151ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 354.8968ms, avg: 0.3549ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 190.3543ms, avg: 0.1904ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1607.0743ms, avg: 1.6071ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 185.7190ms, avg: 0.1857ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 109.3462ms, avg: 0.1093ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 353.2302ms, avg: 0.3532ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 105.3598ms, avg: 0.1054ms
                                        H=2048, W=2048, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 634.3250ms, avg: 0.6343ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 4849.2138ms, avg: 4.8492ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 525.7766ms, avg: 0.5258ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1399.7049ms, avg: 1.3997ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 575.5227ms, avg: 0.5755ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4799.3226ms, avg: 4.7993ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 546.9153ms, avg: 0.5469ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 465.2953ms, avg: 0.4653ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1331.4936ms, avg: 1.3315ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 468.0917ms, avg: 0.4681ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 318.6963ms, avg: 0.3187ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3122.4017ms, avg: 3.1224ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 125.0925ms, avg: 0.1251ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 443.6190ms, avg: 0.4436ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 322.1705ms, avg: 0.3222ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3100.6472ms, avg: 3.1006ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 304.4932ms, avg: 0.3045ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 118.9096ms, avg: 0.1189ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 444.0327ms, avg: 0.4440ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 116.3507ms, avg: 0.1164ms
                                        H=2048, W=2048, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 1049.5231ms, avg: 1.0495ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9336.5195ms, avg: 9.3365ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 644.5889ms, avg: 0.6446ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1784.1518ms, avg: 1.7842ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1065.7082ms, avg: 1.0657ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9287.1132ms, avg: 9.2871ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1013.7298ms, avg: 1.0137ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 599.5138ms, avg: 0.5995ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1709.2147ms, avg: 1.7092ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 614.1117ms, avg: 0.6141ms
-------------------------------------------------------------------------------------
                                        H=2048, W=2048, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 712.1158ms, avg: 0.7121ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6852.7417ms, avg: 6.8527ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 185.3240ms, avg: 0.1853ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 715.5173ms, avg: 0.7155ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 729.1985ms, avg: 0.7292ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6832.9599ms, avg: 6.8330ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 688.4756ms, avg: 0.6885ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 179.9355ms, avg: 0.1799ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 715.5015ms, avg: 0.7155ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 181.5319ms, avg: 0.1815ms
                                        H=2048, W=2048, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 2428.9246ms, avg: 2.4289ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20553.5309ms, avg: 20.5535ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 984.5648ms, avg: 0.9846ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 2906.9414ms, avg: 2.9069ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2482.6591ms, avg: 2.4827ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20498.3683ms, avg: 20.4984ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2353.5531ms, avg: 2.3536ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 947.0334ms, avg: 0.9470ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2847.6043ms, avg: 2.8476ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 956.9926ms, avg: 0.9570ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 363.2872ms, avg: 0.3633ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 876.0102ms, avg: 0.8760ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 181.8833ms, avg: 0.1819ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 349.5045ms, avg: 0.3495ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 330.8737ms, avg: 0.3309ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 843.7710ms, avg: 0.8438ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 330.5976ms, avg: 0.3306ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 160.8546ms, avg: 0.1609ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 339.0489ms, avg: 0.3390ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 153.0454ms, avg: 0.1530ms
                                        H=2048, W=4096, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 1014.6270ms, avg: 1.0146ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2534.6406ms, avg: 2.5346ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 476.4528ms, avg: 0.4765ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1186.0523ms, avg: 1.1861ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 912.4703ms, avg: 0.9125ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2448.0195ms, avg: 2.4480ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 912.9047ms, avg: 0.9129ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 386.3902ms, avg: 0.3864ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 990.3090ms, avg: 0.9903ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 387.1024ms, avg: 0.3871ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 385.2890ms, avg: 0.3853ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2410.6565ms, avg: 2.4107ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 188.3848ms, avg: 0.1884ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 521.7376ms, avg: 0.5217ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 347.8515ms, avg: 0.3479ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2371.7492ms, avg: 2.3717ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 342.2694ms, avg: 0.3423ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 169.1744ms, avg: 0.1692ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 514.7111ms, avg: 0.5147ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 163.0352ms, avg: 0.1630ms
                                        H=2048, W=4096, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 1131.6283ms, avg: 1.1316ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7190.7101ms, avg: 7.1907ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 710.2566ms, avg: 0.7103ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 2032.3930ms, avg: 2.0324ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 993.6604ms, avg: 0.9937ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7118.6140ms, avg: 7.1186ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 975.4419ms, avg: 0.9754ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 591.1350ms, avg: 0.5911ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1847.6791ms, avg: 1.8477ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 597.8732ms, avg: 0.5979ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 414.7105ms, avg: 0.4147ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 3246.6917ms, avg: 3.2467ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 226.8353ms, avg: 0.2268ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 699.6748ms, avg: 0.6997ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 379.3209ms, avg: 0.3793ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3209.4510ms, avg: 3.2095ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 368.2442ms, avg: 0.3682ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 214.9386ms, avg: 0.2149ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 698.8387ms, avg: 0.6988ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 208.2448ms, avg: 0.2082ms
                                        H=2048, W=4096, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 1277.1878ms, avg: 1.2772ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 9693.9580ms, avg: 9.6940ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1047.7054ms, avg: 1.0477ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 2781.8661ms, avg: 2.7819ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1151.1939ms, avg: 1.1512ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9593.5361ms, avg: 9.5935ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1089.5360ms, avg: 1.0895ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 927.3162ms, avg: 0.9273ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2644.5694ms, avg: 2.6446ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 929.4448ms, avg: 0.9294ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 636.0006ms, avg: 0.6360ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6239.5430ms, avg: 6.2395ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 246.0520ms, avg: 0.2461ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 880.4665ms, avg: 0.8805ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 640.5380ms, avg: 0.6405ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6197.5780ms, avg: 6.1976ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 608.4945ms, avg: 0.6085ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 234.7357ms, avg: 0.2347ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 880.4178ms, avg: 0.8804ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 230.5217ms, avg: 0.2305ms
                                        H=2048, W=4096, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 2098.3880ms, avg: 2.0984ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 18666.7478ms, avg: 18.6667ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1290.1068ms, avg: 1.2901ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 3556.1016ms, avg: 3.5561ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2122.2293ms, avg: 2.1222ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 18568.8164ms, avg: 18.5688ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2022.2654ms, avg: 2.0223ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1197.1879ms, avg: 1.1972ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3408.8500ms, avg: 3.4088ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1228.9202ms, avg: 1.2289ms
-------------------------------------------------------------------------------------
                                        H=2048, W=4096, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 1420.9380ms, avg: 1.4209ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 13699.2326ms, avg: 13.6992ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 366.5521ms, avg: 0.3666ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1424.4983ms, avg: 1.4245ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1451.1755ms, avg: 1.4512ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 13659.7936ms, avg: 13.6598ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1368.9938ms, avg: 1.3690ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 354.4869ms, avg: 0.3545ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1423.3844ms, avg: 1.4234ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 351.3405ms, avg: 0.3513ms
                                        H=2048, W=4096, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.172325e-07, iters: 1000, time: 4847.6689ms, avg: 4.8477ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41099.0400ms, avg: 41.0990ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 1968.3473ms, avg: 1.9683ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 5822.8927ms, avg: 5.8229ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4952.0578ms, avg: 4.9521ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40857.0395ms, avg: 40.8570ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4691.4704ms, avg: 4.6915ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1895.7038ms, avg: 1.8957ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5719.9781ms, avg: 5.7200ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1917.0442ms, avg: 1.9170ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 182.8711ms, avg: 0.1829ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 437.4166ms, avg: 0.4374ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 92.6247ms, avg: 0.0926ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 176.8632ms, avg: 0.1769ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 166.9416ms, avg: 0.1669ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 421.1392ms, avg: 0.4211ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 166.2745ms, avg: 0.1663ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.7976ms, avg: 0.0818ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 174.4521ms, avg: 0.1745ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.4671ms, avg: 0.0785ms
                                        H=4096, W=1024, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 507.6890ms, avg: 0.5077ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1275.5127ms, avg: 1.2755ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 240.9818ms, avg: 0.2410ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 596.2551ms, avg: 0.5963ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 458.1749ms, avg: 0.4582ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1227.0246ms, avg: 1.2270ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 457.5591ms, avg: 0.4576ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 191.9572ms, avg: 0.1920ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 504.6797ms, avg: 0.5047ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 191.7748ms, avg: 0.1918ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 193.8195ms, avg: 0.1938ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1209.4061ms, avg: 1.2094ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 94.9211ms, avg: 0.0949ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 261.8303ms, avg: 0.2618ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 173.8153ms, avg: 0.1738ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1189.2672ms, avg: 1.1893ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 172.8158ms, avg: 0.1728ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 85.6452ms, avg: 0.0856ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 261.0157ms, avg: 0.2610ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.9147ms, avg: 0.0819ms
                                        H=4096, W=1024, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 560.1234ms, avg: 0.5601ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3603.2832ms, avg: 3.6033ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 356.0219ms, avg: 0.3560ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1028.9545ms, avg: 1.0290ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 497.9064ms, avg: 0.4979ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3554.8873ms, avg: 3.5549ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 489.0149ms, avg: 0.4890ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 291.8816ms, avg: 0.2919ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 936.0011ms, avg: 0.9360ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 294.5340ms, avg: 0.2945ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 209.2350ms, avg: 0.2092ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1621.6621ms, avg: 1.6217ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 117.3573ms, avg: 0.1174ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 354.7311ms, avg: 0.3547ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 191.9422ms, avg: 0.1919ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1603.5321ms, avg: 1.6035ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 185.3027ms, avg: 0.1853ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 109.9477ms, avg: 0.1099ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 352.9725ms, avg: 0.3530ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 105.8762ms, avg: 0.1059ms
                                        H=4096, W=1024, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 631.5999ms, avg: 0.6316ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 4841.6204ms, avg: 4.8416ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 528.2998ms, avg: 0.5283ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1402.4653ms, avg: 1.4025ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 576.5915ms, avg: 0.5766ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4790.9162ms, avg: 4.7909ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 547.0173ms, avg: 0.5470ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 466.8334ms, avg: 0.4668ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1335.0737ms, avg: 1.3351ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 470.9017ms, avg: 0.4709ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 318.1586ms, avg: 0.3182ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3116.6034ms, avg: 3.1166ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 125.4234ms, avg: 0.1254ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 442.8847ms, avg: 0.4429ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 322.1128ms, avg: 0.3221ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3094.4719ms, avg: 3.0945ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 306.4783ms, avg: 0.3065ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 118.6075ms, avg: 0.1186ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 442.9431ms, avg: 0.4429ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 117.9085ms, avg: 0.1179ms
                                        H=4096, W=1024, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 1049.5574ms, avg: 1.0496ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9324.0721ms, avg: 9.3241ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 652.2701ms, avg: 0.6523ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1787.5860ms, avg: 1.7876ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1067.6348ms, avg: 1.0676ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9274.2639ms, avg: 9.2743ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1015.7161ms, avg: 1.0157ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 605.9482ms, avg: 0.6059ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1718.9872ms, avg: 1.7190ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 620.5840ms, avg: 0.6206ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1024, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 713.5484ms, avg: 0.7135ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6840.6107ms, avg: 6.8406ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 187.3422ms, avg: 0.1873ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 713.4454ms, avg: 0.7134ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 729.6088ms, avg: 0.7296ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6818.0490ms, avg: 6.8180ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 689.0817ms, avg: 0.6891ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 182.0655ms, avg: 0.1821ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 713.0449ms, avg: 0.7130ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 183.4936ms, avg: 0.1835ms
                                        H=4096, W=1024, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 2425.1614ms, avg: 2.4252ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20527.6792ms, avg: 20.5277ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 1001.3001ms, avg: 1.0013ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 2944.3517ms, avg: 2.9444ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2466.1629ms, avg: 2.4662ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20474.0784ms, avg: 20.4741ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2356.3919ms, avg: 2.3564ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 965.1434ms, avg: 0.9651ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2880.9383ms, avg: 2.8809ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 973.5403ms, avg: 0.9735ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 362.8204ms, avg: 0.3628ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 871.8145ms, avg: 0.8718ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 181.6754ms, avg: 0.1817ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 349.2012ms, avg: 0.3492ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 329.7186ms, avg: 0.3297ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 839.3204ms, avg: 0.8393ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 329.3207ms, avg: 0.3293ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 160.2297ms, avg: 0.1602ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 338.6579ms, avg: 0.3387ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 152.9303ms, avg: 0.1529ms
                                        H=4096, W=2048, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1012.8622ms, avg: 1.0129ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2544.1935ms, avg: 2.5442ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 476.5191ms, avg: 0.4765ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1185.4010ms, avg: 1.1854ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 913.9943ms, avg: 0.9140ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2448.1289ms, avg: 2.4481ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 912.7917ms, avg: 0.9128ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 383.8069ms, avg: 0.3838ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 991.0185ms, avg: 0.9910ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 383.4927ms, avg: 0.3835ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 385.3867ms, avg: 0.3854ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2410.4373ms, avg: 2.4104ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 186.9729ms, avg: 0.1870ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 520.8220ms, avg: 0.5208ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 347.9061ms, avg: 0.3479ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2371.5696ms, avg: 2.3716ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 341.7511ms, avg: 0.3418ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 168.3385ms, avg: 0.1683ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 514.5028ms, avg: 0.5145ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 162.9713ms, avg: 0.1630ms
                                        H=4096, W=2048, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1129.1792ms, avg: 1.1292ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7190.1927ms, avg: 7.1902ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 707.2275ms, avg: 0.7072ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 2044.8925ms, avg: 2.0449ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 997.9222ms, avg: 0.9979ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7093.8942ms, avg: 7.0939ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 978.5247ms, avg: 0.9785ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 581.6321ms, avg: 0.5816ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1856.1971ms, avg: 1.8562ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 590.2843ms, avg: 0.5903ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 416.1811ms, avg: 0.4162ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 3234.7667ms, avg: 3.2348ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 230.0024ms, avg: 0.2300ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 699.8353ms, avg: 0.6998ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 383.4162ms, avg: 0.3834ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3198.3418ms, avg: 3.1983ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 369.5424ms, avg: 0.3695ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 215.9481ms, avg: 0.2159ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 697.7131ms, avg: 0.6977ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 208.0903ms, avg: 0.2081ms
                                        H=4096, W=2048, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 1277.1940ms, avg: 1.2772ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 9661.8700ms, avg: 9.6619ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1057.3168ms, avg: 1.0573ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 2791.9543ms, avg: 2.7920ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1146.3587ms, avg: 1.1464ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9560.9300ms, avg: 9.5609ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1088.4955ms, avg: 1.0885ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 935.2899ms, avg: 0.9353ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2651.9563ms, avg: 2.6520ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 938.3097ms, avg: 0.9383ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 636.1501ms, avg: 0.6362ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6217.8230ms, avg: 6.2178ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 249.2580ms, avg: 0.2493ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 877.6851ms, avg: 0.8777ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 640.1587ms, avg: 0.6402ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6176.1436ms, avg: 6.1761ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 608.6600ms, avg: 0.6087ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 233.8867ms, avg: 0.2339ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 877.5277ms, avg: 0.8775ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 232.8863ms, avg: 0.2329ms
                                        H=4096, W=2048, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 2098.8226ms, avg: 2.0988ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 18606.3025ms, avg: 18.6063ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1293.9830ms, avg: 1.2940ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 3559.4313ms, avg: 3.5594ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2123.3144ms, avg: 2.1233ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 18506.5997ms, avg: 18.5066ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2023.6206ms, avg: 2.0236ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1204.8843ms, avg: 1.2049ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3405.1118ms, avg: 3.4051ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1238.4536ms, avg: 1.2385ms
-------------------------------------------------------------------------------------
                                        H=4096, W=2048, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 1422.7259ms, avg: 1.4227ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 13652.6542ms, avg: 13.6527ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 7.4505806e-08, iters: 1000, time: 369.8621ms, avg: 0.3699ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 1419.2202ms, avg: 1.4192ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1450.2394ms, avg: 1.4502ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 13611.3214ms, avg: 13.6113ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1370.3558ms, avg: 1.3704ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 358.1285ms, avg: 0.3581ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1417.8047ms, avg: 1.4178ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 359.8816ms, avg: 0.3599ms
                                        H=4096, W=2048, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 4844.7323ms, avg: 4.8447ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40959.8300ms, avg: 40.9598ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 1959.5153ms, avg: 1.9595ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 5800.1435ms, avg: 5.8001ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4916.4779ms, avg: 4.9165ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 40856.1521ms, avg: 40.8562ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4688.4823ms, avg: 4.6885ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1887.8455ms, avg: 1.8878ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5676.5952ms, avg: 5.6766ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1915.7808ms, avg: 1.9158ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=3, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 720.6364ms, avg: 0.7206ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1740.5524ms, avg: 1.7406ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 360.4164ms, avg: 0.3604ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 695.2605ms, avg: 0.6953ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 655.9815ms, avg: 0.6560ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1675.9198ms, avg: 1.6759ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 655.4193ms, avg: 0.6554ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 319.0930ms, avg: 0.3191ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 672.0166ms, avg: 0.6720ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 302.8491ms, avg: 0.3028ms
                                        H=4096, W=4096, ksz=3, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 3.5762787e-07, iters: 1000, time: 2025.4393ms, avg: 2.0254ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5083.6105ms, avg: 5.0836ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 949.7476ms, avg: 0.9497ms
                 out_f32_blur_sep_double: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 2369.2949ms, avg: 2.3693ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1823.6804ms, avg: 1.8237ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4892.3748ms, avg: 4.8924ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1823.4754ms, avg: 1.8235ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 772.0981ms, avg: 0.7721ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1977.9196ms, avg: 1.9779ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 776.1767ms, avg: 0.7762ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=5, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 766.4959ms, avg: 0.7665ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4815.6011ms, avg: 4.8156ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 374.0067ms, avg: 0.3740ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 1039.5303ms, avg: 1.0395ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 691.9992ms, avg: 0.6920ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4737.5329ms, avg: 4.7375ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 679.4331ms, avg: 0.6794ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 337.3859ms, avg: 0.3374ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1023.2234ms, avg: 1.0232ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 322.2218ms, avg: 0.3222ms
                                        H=4096, W=4096, ksz=5, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 2265.0201ms, avg: 2.2650ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14368.7119ms, avg: 14.3687ms
                  out_f32_blur_sep_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.7881393e-07, iters: 1000, time: 1429.2355ms, avg: 1.4292ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 4062.2945ms, avg: 4.0623ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1991.8833ms, avg: 1.9919ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14176.9972ms, avg: 14.1770ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1955.1489ms, avg: 1.9551ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1192.0924ms, avg: 1.1921ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3689.6234ms, avg: 3.6896ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1204.3490ms, avg: 1.2043ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=7, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 831.6214ms, avg: 0.8316ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 6463.8851ms, avg: 6.4639ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 455.9259ms, avg: 0.4559ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1396.4312ms, avg: 1.3964ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 759.2742ms, avg: 0.7593ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6389.8242ms, avg: 6.3898ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 733.2237ms, avg: 0.7332ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 426.2850ms, avg: 0.4263ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1387.5821ms, avg: 1.3876ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 412.3716ms, avg: 0.4124ms
                                        H=4096, W=4096, ksz=7, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 2552.2399ms, avg: 2.5522ms
                     out_f32_blur_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 19233.5589ms, avg: 19.2336ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 2093.4165ms, avg: 2.0934ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 5559.2563ms, avg: 5.5593ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2300.0236ms, avg: 2.3000ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19179.8589ms, avg: 19.1799ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2174.9418ms, avg: 2.1749ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1860.1158ms, avg: 1.8601ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5274.6525ms, avg: 5.2747ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1860.1418ms, avg: 1.8601ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=9, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 1286.4740ms, avg: 1.2865ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12425.8747ms, avg: 12.4259ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 494.0252ms, avg: 0.4940ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 1747.6954ms, avg: 1.7477ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1277.8945ms, avg: 1.2779ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12341.1140ms, avg: 12.3411ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1207.9909ms, avg: 1.2080ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 463.6211ms, avg: 0.4636ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 1747.2024ms, avg: 1.7472ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 457.7925ms, avg: 0.4578ms
                                        H=4096, W=4096, ksz=9, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 4193.2766ms, avg: 4.1933ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37041.7476ms, avg: 37.0417ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 2571.8982ms, avg: 2.5719ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 7099.3736ms, avg: 7.0994ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4230.7172ms, avg: 4.2307ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36991.0638ms, avg: 36.9911ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4040.6144ms, avg: 4.0406ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2389.1511ms, avg: 2.3892ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6785.5597ms, avg: 6.7856ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2457.6497ms, avg: 2.4576ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ksz=15, ch=1
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.682209e-07, iters: 1000, time: 2840.3394ms, avg: 2.8403ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27286.4985ms, avg: 27.2865ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 731.4138ms, avg: 0.7314ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 2829.6478ms, avg: 2.8296ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2898.2863ms, avg: 2.8983ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27209.6241ms, avg: 27.2096ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2729.3622ms, avg: 2.7294ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 705.0111ms, avg: 0.7050ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2828.3930ms, avg: 2.8284ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 700.8159ms, avg: 0.7008ms
                                        H=4096, W=4096, ksz=15, ch=3
                      out_f32_blur_float: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-07, iters: 1000, time: 9683.9495ms, avg: 9.6839ms
                     out_f32_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81884.0568ms, avg: 81.8841ms
                  out_f32_blur_sep_float: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 8.940697e-08, iters: 1000, time: 3929.7252ms, avg: 3.9297ms
                 out_f32_blur_sep_double: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.9802322e-08, iters: 1000, time: 11653.7561ms, avg: 11.6538ms
                       out_u8_blur_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9897.1395ms, avg: 9.8971ms
                      out_u8_blur_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81667.6385ms, avg: 81.6676ms
                       out_u8_blur_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9376.4658ms, avg: 9.3765ms
                   out_u8_blur_sep_float: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3795.3134ms, avg: 3.7953ms
                  out_u8_blur_sep_double: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 11431.1881ms, avg: 11.4312ms
                   out_u8_blur_sep_int32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3837.9068ms, avg: 3.8379ms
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
