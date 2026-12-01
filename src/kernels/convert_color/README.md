# ConvertColor

## 介绍

包含以下内容：

- [x] BGR2RGB / BGR2RGBA / BGR2BGRA / BGR2GRAY / GRAY2BGR / GRAY2BGRA (uint8 & float32)
- [x] BGR2YCrCb / YCrCb2BGR / BGR2YUV / YUV2BGR / BGR2XYZ / XYZ2BGR (uint8 & float32)
- [x] BGR2HSV / HSV2BGR / BGR2HLS / HLS2BGR (常量内存整数查表加速 + uint8 精度对齐 OpenCV)
- [x] BGR2Lab (uint8 & float32 33^3 三线性插值查找表，严格对齐 OpenCV)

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
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.7215ms, avg: 0.0067ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 8.4548ms, avg: 0.0085ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.9436ms, avg: 0.0079ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2079ms, avg: 0.0072ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2336ms, avg: 0.0072ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2117ms, avg: 0.0072ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.2479ms, avg: 0.0072ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.4148ms, avg: 0.0274ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 0.23%, 1e-3: 0.23%, 1e-6: 0.23%, max_diff: 1.0, iters: 1000, time: 10.6068ms, avg: 0.0106ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.4830ms, avg: 0.0275ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.0498%, 1e-3: 0.0498%, 1e-6: 0.0498%, max_diff: 1.0, iters: 1000, time: 8.5013ms, avg: 0.0085ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.1423ms, avg: 0.0101ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0492%, 1e-3: 0.0492%, 1e-6: 0.0492%, max_diff: 1.0, iters: 1000, time: 8.5020ms, avg: 0.0085ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0784ms, avg: 0.0071ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1790ms, avg: 0.0072ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1263ms, avg: 0.0071ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0136ms, avg: 0.0070ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.0188ms, avg: 0.0070ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 13.1724ms, avg: 0.0132ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.9813ms, avg: 0.0110ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.9768ms, avg: 0.0110ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.6329ms, avg: 0.0046ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.6327ms, avg: 0.0046ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.5523ms, avg: 0.0216ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 29.1915ms, avg: 0.0292ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5487ms, avg: 0.0315ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 31.8170ms, avg: 0.0318ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 31.8153ms, avg: 0.0318ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 31.8701ms, avg: 0.0319ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 31.8742ms, avg: 0.0319ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 31.8792ms, avg: 0.0319ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.3381ms, avg: 0.0323ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 31.8699ms, avg: 0.0319ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 31.9712ms, avg: 0.0320ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 32.2716ms, avg: 0.0323ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 31.9898ms, avg: 0.0320ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 32.1794ms, avg: 0.0322ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 32.2292ms, avg: 0.0322ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 32.2630ms, avg: 0.0323ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.8842ms, avg: 0.0319ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.9061ms, avg: 0.0319ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.254%, 1e-6: 0.254%, max_diff: 0.015625, iters: 1000, time: 75.9525ms, avg: 0.0760ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.5186ms, avg: 0.0365ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.6954ms, avg: 0.0217ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.6846ms, avg: 0.0217ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.8461ms, avg: 0.0148ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.5259ms, avg: 0.0175ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3280ms, avg: 0.0173ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2648ms, avg: 0.0173ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2839ms, avg: 0.0173ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3039ms, avg: 0.0173ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4210ms, avg: 0.0174ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 53.2999ms, avg: 0.0533ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 0.234%, 1e-3: 0.234%, 1e-6: 0.234%, max_diff: 1.0, iters: 1000, time: 21.0502ms, avg: 0.0211ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 53.0615ms, avg: 0.0531ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.0499%, 1e-3: 0.0499%, 1e-6: 0.0499%, max_diff: 1.0, iters: 1000, time: 18.0230ms, avg: 0.0180ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.5019ms, avg: 0.0205ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0499%, 1e-3: 0.0499%, 1e-6: 0.0499%, max_diff: 1.0, iters: 1000, time: 17.9937ms, avg: 0.0180ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3299ms, avg: 0.0173ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3130ms, avg: 0.0173ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2548ms, avg: 0.0173ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2772ms, avg: 0.0173ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.2241ms, avg: 0.0172ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 24.8718ms, avg: 0.0249ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7749ms, avg: 0.0198ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.6908ms, avg: 0.0197ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.8036ms, avg: 0.0128ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7852ms, avg: 0.0128ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.3544ms, avg: 0.0414ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.4585ms, avg: 0.0565ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2342ms, avg: 0.0612ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.8534ms, avg: 0.0619ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.8920ms, avg: 0.0619ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.8961ms, avg: 0.0619ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.8684ms, avg: 0.0619ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.6%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9268ms, avg: 0.0619ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.4149ms, avg: 0.0624ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.6%, max_diff: 3.0517578e-05, iters: 1000, time: 61.8827ms, avg: 0.0619ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.61%, max_diff: 3.0517578e-05, iters: 1000, time: 62.0112ms, avg: 0.0620ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.3705ms, avg: 0.0624ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.6%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9457ms, avg: 0.0619ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.0339ms, avg: 0.0620ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 62.0670ms, avg: 0.0621ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 62.0210ms, avg: 0.0620ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8405ms, avg: 0.0618ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8284ms, avg: 0.0618ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.253%, 1e-6: 0.253%, max_diff: 0.015625, iters: 1000, time: 152.1957ms, avg: 0.1522ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.0850ms, avg: 0.0711ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.0249ms, avg: 0.0410ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.0211ms, avg: 0.0410ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.7173ms, avg: 0.0147ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.6067ms, avg: 0.0176ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4632ms, avg: 0.0175ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4086ms, avg: 0.0174ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3979ms, avg: 0.0174ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3869ms, avg: 0.0174ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.5169ms, avg: 0.0175ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 53.0269ms, avg: 0.0530ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 0.238%, 1e-3: 0.238%, 1e-6: 0.238%, max_diff: 1.0, iters: 1000, time: 21.3799ms, avg: 0.0214ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 52.9883ms, avg: 0.0530ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.0495%, 1e-3: 0.0495%, 1e-6: 0.0495%, max_diff: 1.0, iters: 1000, time: 18.1999ms, avg: 0.0182ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.6239ms, avg: 0.0206ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0499%, 1e-3: 0.0499%, 1e-6: 0.0499%, max_diff: 1.0, iters: 1000, time: 18.3308ms, avg: 0.0183ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3619ms, avg: 0.0174ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4050ms, avg: 0.0174ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4062ms, avg: 0.0174ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3776ms, avg: 0.0174ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3533ms, avg: 0.0174ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 24.7889ms, avg: 0.0248ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.9199ms, avg: 0.0199ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.7442ms, avg: 0.0197ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7351ms, avg: 0.0127ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7330ms, avg: 0.0127ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.4968ms, avg: 0.0415ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 56.2203ms, avg: 0.0562ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.1737ms, avg: 0.0612ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.8379ms, avg: 0.0618ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 61.8784ms, avg: 0.0619ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.8541ms, avg: 0.0619ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 61.8737ms, avg: 0.0619ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9614ms, avg: 0.0620ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.5098ms, avg: 0.0625ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 61.8134ms, avg: 0.0618ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 62.0489ms, avg: 0.0620ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.4354ms, avg: 0.0624ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 61.9555ms, avg: 0.0620ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 62.2263ms, avg: 0.0622ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 62.3796ms, avg: 0.0624ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 62.4709ms, avg: 0.0625ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8415ms, avg: 0.0618ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8963ms, avg: 0.0619ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.253%, 1e-6: 0.253%, max_diff: 0.015625, iters: 1000, time: 152.2784ms, avg: 0.1523ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 71.1148ms, avg: 0.0711ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.1365ms, avg: 0.0411ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.1189ms, avg: 0.0411ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048
   COLOR_GRAY2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.2624ms, avg: 0.0273ms
  COLOR_GRAY2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5050ms, avg: 0.0325ms
    COLOR_BGR2RGB [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.8593ms, avg: 0.0329ms
  COLOR_BGR2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7103ms, avg: 0.0327ms
  COLOR_RGB2YCrCb [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.8290ms, avg: 0.0328ms
    COLOR_BGR2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6519ms, avg: 0.0327ms
    COLOR_RGB2YUV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6819ms, avg: 0.0327ms
    COLOR_BGR2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 102.7715ms, avg: 0.1028ms
    COLOR_HSV2BGR [uint8]: passed: 1e0, 1e-1: 0.235%, 1e-3: 0.235%, 1e-6: 0.235%, max_diff: 1.0, iters: 1000, time: 41.2025ms, avg: 0.0412ms
    COLOR_RGB2HSV [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 102.7329ms, avg: 0.1027ms
    COLOR_BGR2HLS [uint8]: passed: 1e0, 1e-1: 0.0489%, 1e-3: 0.0489%, 1e-6: 0.0489%, max_diff: 1.0, iters: 1000, time: 34.1530ms, avg: 0.0342ms
    COLOR_HLS2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.4140ms, avg: 0.0414ms
    COLOR_RGB2HLS [uint8]: passed: 1e0, 1e-1: 0.0488%, 1e-3: 0.0488%, 1e-6: 0.0488%, max_diff: 1.0, iters: 1000, time: 34.4079ms, avg: 0.0344ms
    COLOR_BGR2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6967ms, avg: 0.0327ms
    COLOR_XYZ2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5255ms, avg: 0.0325ms
    COLOR_RGB2XYZ [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5916ms, avg: 0.0326ms
  COLOR_YCrCb2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5005ms, avg: 0.0325ms
    COLOR_YUV2BGR [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5401ms, avg: 0.0325ms
    COLOR_BGR2Lab [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 49.1974ms, avg: 0.0492ms
   COLOR_BGR2RGBA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.3049ms, avg: 0.0373ms
   COLOR_BGR2BGRA [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 37.4618ms, avg: 0.0375ms
   COLOR_BGR2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.3603ms, avg: 0.0234ms
   COLOR_RGB2GRAY [uint8]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.4251ms, avg: 0.0234ms
 COLOR_GRAY2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.4347ms, avg: 0.0814ms
COLOR_GRAY2BGRA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 112.0868ms, avg: 0.1121ms
  COLOR_BGR2RGB [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.3825ms, avg: 0.1204ms
COLOR_BGR2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 121.3822ms, avg: 0.1214ms
COLOR_RGB2YCrCb [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 5.9604645e-08, iters: 1000, time: 121.3148ms, avg: 0.1213ms
  COLOR_BGR2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 121.2904ms, avg: 0.1213ms
  COLOR_RGB2YUV [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 121.2809ms, avg: 0.1213ms
  COLOR_BGR2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.58%, max_diff: 3.0517578e-05, iters: 1000, time: 121.3446ms, avg: 0.1213ms
  COLOR_HSV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 122.2217ms, avg: 0.1222ms
  COLOR_RGB2HSV [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 121.2535ms, avg: 0.1213ms
  COLOR_BGR2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 121.4702ms, avg: 0.1215ms
  COLOR_HLS2BGR [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 122.2415ms, avg: 0.1222ms
  COLOR_RGB2HLS [float32]: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 2.59%, max_diff: 3.0517578e-05, iters: 1000, time: 121.3946ms, avg: 0.1214ms
  COLOR_BGR2XYZ [float32]: passed: 1e-7, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 1.1920929e-07, iters: 1000, time: 121.6540ms, avg: 0.1217ms
  COLOR_XYZ2BGR [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 4.7683716e-07, iters: 1000, time: 121.7103ms, avg: 0.1217ms
  COLOR_RGB2XYZ [float32]: passed: 1e-6, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, max_diff: 2.3841858e-07, iters: 1000, time: 121.7041ms, avg: 0.1217ms
COLOR_YCrCb2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.3267ms, avg: 0.1213ms
  COLOR_YUV2BGR [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.3086ms, avg: 0.1213ms
  COLOR_BGR2Lab [float32]: passed: 1e-1, 1e-1: 0%, 1e-3: 0.253%, 1e-6: 0.253%, max_diff: 0.015625, iters: 1000, time: 305.3405ms, avg: 0.3053ms
 COLOR_BGR2RGBA [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 140.0123ms, avg: 0.1400ms
 COLOR_BGR2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.4661ms, avg: 0.0795ms
 COLOR_RGB2GRAY [float32]: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.4792ms, avg: 0.0795ms
-------------------------------------------------------------------------------------
```
