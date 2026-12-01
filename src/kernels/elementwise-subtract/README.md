# Elementwise

## 介绍

包含以下内容：
- [x] elementwise_sub_kernel
- [x] elementwise_sub_2D_kernel (2D 布局版本)
- [x] elementwise_sub_32bit_kernel (向量化版本)
- [x] elementwise_sub_32bit_2D_kernel (2D 布局向量化版本)
- [x] elementwise_sub_128bit_kernel (向量化版本)
- [x] elementwise_sub_128bit_2D_kernel (2D 布局向量化版本)
- [x] PyTorch bindings

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 elementwise_sub.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 3.7076ms, avg: 0.0037ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.5850ms, avg: 0.0046ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.5608ms, avg: 0.0066ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.1540ms, avg: 0.0042ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 4.1642ms, avg: 0.0042ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.7441ms, avg: 0.0037ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 3.0859ms, avg: 0.0031ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 15.8162ms, avg: 0.0158ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.1393ms, avg: 0.0161ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 15.9185ms, avg: 0.0159ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.3333ms, avg: 0.0163ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 4.3793ms, avg: 0.0044ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 8.4460ms, avg: 0.0084ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 12.7027ms, avg: 0.0127ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.8238ms, avg: 0.0068ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.8803ms, avg: 0.0069ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.0267ms, avg: 0.0060ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5.1978ms, avg: 0.0052ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.6980ms, avg: 0.0317ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6011ms, avg: 0.0326ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.6122ms, avg: 0.0316ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.8074ms, avg: 0.0318ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 16.1691ms, avg: 0.0162ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 22.6803ms, avg: 0.0227ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 35.6827ms, avg: 0.0357ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.4683ms, avg: 0.0165ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.0105ms, avg: 0.0170ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.9071ms, avg: 0.0179ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.4053ms, avg: 0.0164ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.1079ms, avg: 0.0611ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.5393ms, avg: 0.0625ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.5041ms, avg: 0.0615ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.9974ms, avg: 0.0620ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=8192
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 32.9800ms, avg: 0.0330ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2578ms, avg: 0.0423ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 68.8262ms, avg: 0.0688ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7759ms, avg: 0.0328ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.4860ms, avg: 0.0315ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.8381ms, avg: 0.0328ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.8840ms, avg: 0.0319ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.8200ms, avg: 0.1208ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.2609ms, avg: 0.1213ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.9927ms, avg: 0.1210ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.4900ms, avg: 0.1215ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 4.9839ms, avg: 0.0050ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 10.4256ms, avg: 0.0104ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.3593ms, avg: 0.0164ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.9189ms, avg: 0.0069ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.1437ms, avg: 0.0071ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 6.9945ms, avg: 0.0070ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 5.2009ms, avg: 0.0052ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5232ms, avg: 0.0315ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.8567ms, avg: 0.0329ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.6408ms, avg: 0.0316ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.6894ms, avg: 0.0317ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 16.0842ms, avg: 0.0161ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.7211ms, avg: 0.0217ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 34.9052ms, avg: 0.0349ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.3212ms, avg: 0.0163ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.9034ms, avg: 0.0169ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.3900ms, avg: 0.0174ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.5365ms, avg: 0.0165ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.4064ms, avg: 0.0614ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.4163ms, avg: 0.0624ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.7416ms, avg: 0.0617ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.9035ms, avg: 0.0619ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 33.0689ms, avg: 0.0331ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2139ms, avg: 0.0422ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 67.0202ms, avg: 0.0670ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5296ms, avg: 0.0325ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.2846ms, avg: 0.0313ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.4998ms, avg: 0.0325ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.7731ms, avg: 0.0318ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.5142ms, avg: 0.1205ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.5971ms, avg: 0.1216ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.1188ms, avg: 0.1211ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.1872ms, avg: 0.1212ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=8192
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 62.2346ms, avg: 0.0622ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 83.0176ms, avg: 0.0830ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 135.8800ms, avg: 0.1359ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.2320ms, avg: 0.0622ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 60.5683ms, avg: 0.0606ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 63.3032ms, avg: 0.0633ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.9099ms, avg: 0.0619ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.5628ms, avg: 0.2386ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.9925ms, avg: 0.2390ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.0196ms, avg: 0.2390ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.7511ms, avg: 0.2398ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024
             torch_sub_u8: passed: 1e3, 1e-1: 49.9%, 1e-3: 49.9%, 1e-6: 49.9%, max_diff: 128.0, iters: 1000, time: 16.0847ms, avg: 0.0161ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.9419ms, avg: 0.0219ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 34.8818ms, avg: 0.0349ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.4866ms, avg: 0.0165ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.9241ms, avg: 0.0169ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 17.4320ms, avg: 0.0174ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 16.4742ms, avg: 0.0165ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.1975ms, avg: 0.0612ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.2962ms, avg: 0.0623ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.4061ms, avg: 0.0614ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.6970ms, avg: 0.0617ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 32.7203ms, avg: 0.0327ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.4309ms, avg: 0.0424ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 66.9537ms, avg: 0.0670ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.5518ms, avg: 0.0326ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.4541ms, avg: 0.0315ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.2566ms, avg: 0.0323ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.8029ms, avg: 0.0318ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.8227ms, avg: 0.1208ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.2759ms, avg: 0.1213ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.9176ms, avg: 0.1209ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.2366ms, avg: 0.1212ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 62.4719ms, avg: 0.0625ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 83.5750ms, avg: 0.0836ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 134.8681ms, avg: 0.1349ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.0737ms, avg: 0.0621ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 60.7724ms, avg: 0.0608ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 63.3254ms, avg: 0.0633ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8017ms, avg: 0.0618ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.6730ms, avg: 0.2387ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.2373ms, avg: 0.2392ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.1803ms, avg: 0.2392ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.4116ms, avg: 0.2394ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=8192
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 121.1381ms, avg: 0.1211ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 164.0661ms, avg: 0.1641ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 270.4844ms, avg: 0.2705ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.1586ms, avg: 0.1212ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 119.1556ms, avg: 0.1192ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 124.2819ms, avg: 0.1243ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.2082ms, avg: 0.1212ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 474.5326ms, avg: 0.4745ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.0512ms, avg: 0.4751ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.6284ms, avg: 0.4756ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 476.2053ms, avg: 0.4762ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=8192, W=1024
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 32.5449ms, avg: 0.0325ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.2556ms, avg: 0.0423ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 68.5320ms, avg: 0.0685ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6161ms, avg: 0.0326ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.5390ms, avg: 0.0315ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.6362ms, avg: 0.0326ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 31.6772ms, avg: 0.0317ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.7912ms, avg: 0.1208ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.2921ms, avg: 0.1213ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 120.8801ms, avg: 0.1209ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.3102ms, avg: 0.1213ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=8192, W=2048
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 62.3667ms, avg: 0.0624ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.3786ms, avg: 0.0824ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 136.7080ms, avg: 0.1367ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.8963ms, avg: 0.0619ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 60.4963ms, avg: 0.0605ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.7470ms, avg: 0.0627ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.0289ms, avg: 0.0620ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 238.6720ms, avg: 0.2387ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.2244ms, avg: 0.2392ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.2237ms, avg: 0.2392ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.4066ms, avg: 0.2394ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=8192, W=4096
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 121.2018ms, avg: 0.1212ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 164.0048ms, avg: 0.1640ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 267.5936ms, avg: 0.2676ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.1379ms, avg: 0.1211ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 119.1497ms, avg: 0.1191ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 124.5708ms, avg: 0.1246ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.3191ms, avg: 0.1213ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 474.5691ms, avg: 0.4746ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.0562ms, avg: 0.4751ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.6517ms, avg: 0.4757ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 475.4856ms, avg: 0.4755ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=8192, W=8192
             torch_sub_u8: passed: 1e3, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 128.0, iters: 1000, time: 238.8525ms, avg: 0.2389ms
                   sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 327.2548ms, avg: 0.3273ms
                sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 535.4989ms, avg: 0.5355ms
             32bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 237.8504ms, avg: 0.2379ms
            128bit_sub_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 235.8308ms, avg: 0.2358ms
          32bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 245.0135ms, avg: 0.2450ms
         128bit_sub_2D_u8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 239.4164ms, avg: 0.2394ms
-------------------------------------------------------------------------------------
            torch_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 946.0995ms, avg: 0.9461ms
                  sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 945.0033ms, avg: 0.9450ms
           128bit_sub_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 947.6411ms, avg: 0.9476ms
        128bit_sub_2D_f32: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 948.5424ms, avg: 0.9485ms
-------------------------------------------------------------------------------------
```
