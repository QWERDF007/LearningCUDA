# cvtColor

## 介绍

包含以下内容：
- [x] BGR2RGB, BGR2RGBA
- [x] BGR2Gray, Gray2BGR, Gray2BGRA
- [x] BGR2YCrCb, YCrCb2BGR
- [x] BGR2YUV, YUV2BGR
- [x] BGR2XYZ, XZY2BGR
- [x] BGR2HSV, HSV2BGR
- [x] BGR2HLS, HLS2BGR
- [x] BGR2Lab

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 convert_color.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.7368ms, avg: 0.0067ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 8.4653ms, avg: 0.0085ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.9515ms, avg: 0.0080ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2079ms, avg: 0.0072ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2305ms, avg: 0.0072ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2155ms, avg: 0.0072ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2377ms, avg: 0.0072ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.4530ms, avg: 0.0795ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 33.4%, 1e-3: 33.4%, 1e-6: 33.4%, max_diff: 1.0, iters: 1000, time: 10.7617ms, avg: 0.0108ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.4361ms, avg: 0.0794ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.05%, 1e-3: 0.05%, 1e-6: 0.05%, max_diff: 1.0, iters: 1000, time: 8.4987ms, avg: 0.0085ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.1242ms, avg: 0.0101ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0498%, 1e-3: 0.0498%, 1e-6: 0.0498%, max_diff: 1.0, iters: 1000, time: 8.5518ms, avg: 0.0086ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0646ms, avg: 0.0071ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0639ms, avg: 0.0071ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0961ms, avg: 0.0071ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0281ms, avg: 0.0070ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0353ms, avg: 0.0070ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 13.1156ms, avg: 0.0131ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.9859ms, avg: 0.0110ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.9932ms, avg: 0.0110ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.6580ms, avg: 0.0047ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.6601ms, avg: 0.0047ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.5733ms, avg: 0.0216ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.6822ms, avg: 0.0287ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5566ms, avg: 0.0316ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 31.8367ms, avg: 0.0318ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 31.8387ms, avg: 0.0318ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 31.8363ms, avg: 0.0318ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 31.8284ms, avg: 0.0318ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.61%, max_diff: 3.0517578e-05, iters: 1000, time: 31.8527ms, avg: 0.0319ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5203ms, avg: 0.0325ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 31.9610ms, avg: 0.0320ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.61%, max_diff: 3.0517578e-05, iters: 1000, time: 31.9719ms, avg: 0.0320ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 32.3792ms, avg: 0.0324ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 31.9643ms, avg: 0.0320ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 32.2571ms, avg: 0.0323ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 32.2325ms, avg: 0.0322ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 32.2526ms, avg: 0.0323ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.8570ms, avg: 0.0319ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.8868ms, avg: 0.0319ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.256%, 1e-6: 0.256%, max_diff: 0.015625, iters: 1000, time: 76.4213ms, avg: 0.0764ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.5365ms, avg: 0.0365ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.7054ms, avg: 0.0217ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.7006ms, avg: 0.0217ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.8528ms, avg: 0.0149ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.5207ms, avg: 0.0175ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3266ms, avg: 0.0173ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2732ms, avg: 0.0173ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2899ms, avg: 0.0173ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2758ms, avg: 0.0173ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3850ms, avg: 0.0174ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.6248ms, avg: 0.1566ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 33.4%, 1e-3: 33.4%, 1e-6: 33.4%, max_diff: 1.0, iters: 1000, time: 21.0092ms, avg: 0.0210ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.6823ms, avg: 0.1567ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.0495%, 1e-3: 0.0495%, 1e-6: 0.0495%, max_diff: 1.0, iters: 1000, time: 18.0132ms, avg: 0.0180ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.5038ms, avg: 0.0205ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0496%, 1e-3: 0.0496%, 1e-6: 0.0496%, max_diff: 1.0, iters: 1000, time: 18.0583ms, avg: 0.0181ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2744ms, avg: 0.0173ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3001ms, avg: 0.0173ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3197ms, avg: 0.0173ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2451ms, avg: 0.0172ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2954ms, avg: 0.0173ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 24.8225ms, avg: 0.0248ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7582ms, avg: 0.0198ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7115ms, avg: 0.0197ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.8169ms, avg: 0.0128ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7928ms, avg: 0.0128ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.3358ms, avg: 0.0413ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.6032ms, avg: 0.0566ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3651ms, avg: 0.0614ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.8637ms, avg: 0.0619ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.9040ms, avg: 0.0619ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.9440ms, avg: 0.0619ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.8722ms, avg: 0.0619ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.6%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9109ms, avg: 0.0619ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.6969ms, avg: 0.0627ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 61.8541ms, avg: 0.0619ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9993ms, avg: 0.0620ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.5837ms, avg: 0.0626ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9521ms, avg: 0.0620ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.0401ms, avg: 0.0620ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 62.0201ms, avg: 0.0620ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 62.0255ms, avg: 0.0620ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.9156ms, avg: 0.0619ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.9652ms, avg: 0.0620ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.257%, 1e-6: 0.257%, max_diff: 0.015625, iters: 1000, time: 152.4801ms, avg: 0.1525ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.0733ms, avg: 0.0711ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.0259ms, avg: 0.0410ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.0213ms, avg: 0.0410ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.7228ms, avg: 0.0147ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6432ms, avg: 0.0176ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4716ms, avg: 0.0175ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4034ms, avg: 0.0174ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4098ms, avg: 0.0174ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4000ms, avg: 0.0174ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.5183ms, avg: 0.0175ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.6784ms, avg: 0.1567ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 33.3%, 1e-3: 33.3%, 1e-6: 33.3%, max_diff: 1.0, iters: 1000, time: 21.2836ms, avg: 0.0213ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 156.6863ms, avg: 0.1567ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.0503%, 1e-3: 0.0503%, 1e-6: 0.0503%, max_diff: 1.0, iters: 1000, time: 18.1806ms, avg: 0.0182ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.6275ms, avg: 0.0206ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0499%, 1e-3: 0.0499%, 1e-6: 0.0499%, max_diff: 1.0, iters: 1000, time: 18.1904ms, avg: 0.0182ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3800ms, avg: 0.0174ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3461ms, avg: 0.0173ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3693ms, avg: 0.0174ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3645ms, avg: 0.0174ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3473ms, avg: 0.0173ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 24.7395ms, avg: 0.0247ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.8612ms, avg: 0.0199ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7916ms, avg: 0.0198ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7854ms, avg: 0.0128ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7475ms, avg: 0.0127ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.5184ms, avg: 0.0415ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 55.8841ms, avg: 0.0559ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3167ms, avg: 0.0613ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.8553ms, avg: 0.0619ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.9202ms, avg: 0.0619ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.8491ms, avg: 0.0618ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.9028ms, avg: 0.0619ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9342ms, avg: 0.0619ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.6988ms, avg: 0.0627ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.57%, max_diff: 3.0517578e-05, iters: 1000, time: 61.8942ms, avg: 0.0619ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 62.0353ms, avg: 0.0620ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.6080ms, avg: 0.0626ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9657ms, avg: 0.0620ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.0787ms, avg: 0.0621ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 62.0630ms, avg: 0.0621ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 62.0453ms, avg: 0.0620ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8641ms, avg: 0.0619ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.9180ms, avg: 0.0619ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.26%, 1e-6: 0.26%, max_diff: 0.015625, iters: 1000, time: 153.1551ms, avg: 0.1532ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.1238ms, avg: 0.0711ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.1444ms, avg: 0.0411ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.1484ms, avg: 0.0411ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.3268ms, avg: 0.0273ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.2632ms, avg: 0.0333ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7435ms, avg: 0.0327ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6366ms, avg: 0.0326ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7666ms, avg: 0.0328ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6986ms, avg: 0.0327ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7280ms, avg: 0.0327ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 313.5846ms, avg: 0.3136ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 33.4%, 1e-3: 33.4%, 1e-6: 33.4%, max_diff: 1.0, iters: 1000, time: 40.7405ms, avg: 0.0407ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 313.8776ms, avg: 0.3139ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.048%, 1e-3: 0.048%, 1e-6: 0.048%, max_diff: 1.0, iters: 1000, time: 34.2565ms, avg: 0.0343ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.6682ms, avg: 0.0417ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0483%, 1e-3: 0.0483%, 1e-6: 0.0483%, max_diff: 1.0, iters: 1000, time: 34.2886ms, avg: 0.0343ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7828ms, avg: 0.0328ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5217ms, avg: 0.0325ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5265ms, avg: 0.0325ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5522ms, avg: 0.0326ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.4922ms, avg: 0.0325ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 49.5498ms, avg: 0.0495ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.3883ms, avg: 0.0374ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.2648ms, avg: 0.0373ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.4332ms, avg: 0.0234ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.4284ms, avg: 0.0234ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.4490ms, avg: 0.0814ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 112.1407ms, avg: 0.1121ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.4009ms, avg: 0.1204ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 121.3505ms, avg: 0.1214ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 121.3677ms, avg: 0.1214ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 121.3334ms, avg: 0.1213ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 121.3233ms, avg: 0.1213ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 121.3720ms, avg: 0.1214ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 122.4306ms, avg: 0.1224ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 121.3067ms, avg: 0.1213ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 121.4979ms, avg: 0.1215ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 122.1530ms, avg: 0.1222ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 121.4292ms, avg: 0.1214ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 121.7852ms, avg: 0.1218ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 121.7897ms, avg: 0.1218ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 121.7601ms, avg: 0.1218ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.3675ms, avg: 0.1214ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.3601ms, avg: 0.1214ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.256%, 1e-6: 0.256%, max_diff: 0.015625, iters: 1000, time: 304.1520ms, avg: 0.3042ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 140.0487ms, avg: 0.1400ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.4899ms, avg: 0.0795ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.4945ms, avg: 0.0795ms
-------------------------------------------------------------------------------------
```
