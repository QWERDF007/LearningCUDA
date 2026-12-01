# Elementwise

## 介绍

包含以下内容：
- [x] elementwise_add_f32_kernel
- [x]  elementwise_add_f32x4_kernel (float4向量化版本)
- [x]  elementwise_add_f16_kernel (fp16版本)
- [x]  elementwise_add_f16x2_kernel (fp16向量化版本)
- [x]  elementwise_add_f16x8_kernel (fp16向量化版本)
- [x]  elementwise_add_f16x8_pack_kernel (fp16向量化版本, pack)
- [x] elementwise_add_u8_kernel
- [x] elementwise_add_u8x4_kernel (uchar4向量化版本)
- [x] elementwise_add_u8x4v_kernel (uint32_t向量化, SIMD指令优化版本)
- [x] elementwise_add_u8x16_pack_kernel (uint32_t向量化, SIMD指令优化版本, pack)
- [x]  PyTorch bindings

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 elementwise_add.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024
            out_u8: a + b = 44 + 64 = c = 108 in decimal: (1e-8), iters: 1000, time: 4.4839ms, avg: 0.0045ms
          out_u8x4: a + b = 44 + 64 = c = 108 in decimal: (1e-8), iters: 1000, time: 4.0655ms, avg: 0.0041ms
         out_u8x4v: a + b = 44 + 64 = c = 108 in decimal: (1e-8), iters: 1000, time: 4.0643ms, avg: 0.0041ms
     out_u8x16pack: a + b = 44 + 64 = c = 108 in decimal: (1e-8), iters: 1000, time: 4.0674ms, avg: 0.0041ms
      out_u8_torch: a + b = 44 + 64 = c = 108 in decimal: (1e-8), iters: 1000, time: 19.9168ms, avg: 0.0199ms
-------------------------------------------------------------------------------------
           out_f32: a + b = -1.1786 + -1.7263 = c = -2.9048 in decimal: (1e-8), iters: 1000, time: 16.1095ms, avg: 0.0161ms
         out_f32x4: a + b = -1.1786 + -1.7263 = c = -2.9048 in decimal: (1e-8), iters: 1000, time: 15.9981ms, avg: 0.0160ms
     out_f32_torch: a + b = -1.1786 + -1.7263 = c = -2.9048 in decimal: (1e-8), iters: 1000, time: 15.8002ms, avg: 0.0158ms
-------------------------------------------------------------------------------------
           out_f16: a + b = -1.1787 + -1.7266 = c = -2.9062 in decimal: (1e-7), iters: 1000, time: 5.0173ms, avg: 0.0050ms
         out_f16x2: a + b = -1.1787 + -1.7266 = c = -2.9062 in decimal: (1e-7), iters: 1000, time: 4.3898ms, avg: 0.0044ms
         out_f16x8: a + b = -1.1787 + -1.7266 = c = -2.9062 in decimal: (1e-7), iters: 1000, time: 4.3843ms, avg: 0.0044ms
     out_f16x8pack: a + b = -1.1787 + -1.7266 = c = -2.9062 in decimal: (1e-7), iters: 1000, time: 4.3049ms, avg: 0.0043ms
     out_f16_torch: a + b = -1.1787 + -1.7266 = c = -2.9062 in decimal: (1e-7), iters: 1000, time: 3.6218ms, avg: 0.0036ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=2048
            out_u8: a + b = 225 + 142 = c = 111 in decimal: (1e-8), iters: 1000, time: 7.7419ms, avg: 0.0077ms
          out_u8x4: a + b = 225 + 142 = c = 111 in decimal: (1e-8), iters: 1000, time: 6.7213ms, avg: 0.0067ms
         out_u8x4v: a + b = 225 + 142 = c = 111 in decimal: (1e-8), iters: 1000, time: 6.6993ms, avg: 0.0067ms
     out_u8x16pack: a + b = 225 + 142 = c = 111 in decimal: (1e-8), iters: 1000, time: 6.7360ms, avg: 0.0067ms
      out_u8_torch: a + b = 225 + 142 = c = 111 in decimal: (1e-8), iters: 1000, time: 4.4942ms, avg: 0.0045ms
-------------------------------------------------------------------------------------
           out_f32: a + b = 0.837 + -0.9055 = c = -0.0686 in decimal: (1e-8), iters: 1000, time: 32.5751ms, avg: 0.0326ms
         out_f32x4: a + b = 0.837 + -0.9055 = c = -0.0686 in decimal: (1e-8), iters: 1000, time: 31.7130ms, avg: 0.0317ms
     out_f32_torch: a + b = 0.837 + -0.9055 = c = -0.0686 in decimal: (1e-8), iters: 1000, time: 31.5688ms, avg: 0.0316ms
-------------------------------------------------------------------------------------
           out_f16: a + b = 0.8369 + -0.9058 = c = -0.0688 in decimal: (1e-7), iters: 1000, time: 17.2420ms, avg: 0.0172ms
         out_f16x2: a + b = 0.8369 + -0.9058 = c = -0.0688 in decimal: (1e-7), iters: 1000, time: 16.1712ms, avg: 0.0162ms
         out_f16x8: a + b = 0.8369 + -0.9058 = c = -0.0688 in decimal: (1e-7), iters: 1000, time: 16.2368ms, avg: 0.0162ms
     out_f16x8pack: a + b = 0.8369 + -0.9058 = c = -0.0688 in decimal: (1e-7), iters: 1000, time: 16.3598ms, avg: 0.0164ms
     out_f16_torch: a + b = 0.8369 + -0.9058 = c = -0.0688 in decimal: (1e-7), iters: 1000, time: 16.0053ms, avg: 0.0160ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=4096
            out_u8: a + b = 206 + 240 = c = 190 in decimal: (1e-8), iters: 1000, time: 21.9150ms, avg: 0.0219ms
          out_u8x4: a + b = 206 + 240 = c = 190 in decimal: (1e-8), iters: 1000, time: 16.2051ms, avg: 0.0162ms
         out_u8x4v: a + b = 206 + 240 = c = 190 in decimal: (1e-8), iters: 1000, time: 16.2017ms, avg: 0.0162ms
     out_u8x16pack: a + b = 206 + 240 = c = 190 in decimal: (1e-8), iters: 1000, time: 16.2456ms, avg: 0.0162ms
      out_u8_torch: a + b = 206 + 240 = c = 190 in decimal: (1e-8), iters: 1000, time: 16.0959ms, avg: 0.0161ms
-------------------------------------------------------------------------------------
           out_f32: a + b = -0.1008 + -0.9596 = c = -1.0604 in decimal: (1e-8), iters: 1000, time: 62.4940ms, avg: 0.0625ms
         out_f32x4: a + b = -0.1008 + -0.9596 = c = -1.0604 in decimal: (1e-8), iters: 1000, time: 61.6622ms, avg: 0.0617ms
     out_f32_torch: a + b = -0.1008 + -0.9596 = c = -1.0604 in decimal: (1e-8), iters: 1000, time: 61.2724ms, avg: 0.0613ms
-------------------------------------------------------------------------------------
           out_f16: a + b = -0.1008 + -0.9595 = c = -1.0605 in decimal: (1e-7), iters: 1000, time: 32.2540ms, avg: 0.0323ms
         out_f16x2: a + b = -0.1008 + -0.9595 = c = -1.0605 in decimal: (1e-7), iters: 1000, time: 32.7759ms, avg: 0.0328ms
         out_f16x8: a + b = -0.1008 + -0.9595 = c = -1.0605 in decimal: (1e-7), iters: 1000, time: 31.7292ms, avg: 0.0317ms
     out_f16x8pack: a + b = -0.1008 + -0.9595 = c = -1.0605 in decimal: (1e-7), iters: 1000, time: 31.9602ms, avg: 0.0320ms
     out_f16_torch: a + b = -0.1008 + -0.9595 = c = -1.0605 in decimal: (1e-7), iters: 1000, time: 31.7793ms, avg: 0.0318ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1024, W=46000
            out_u8: a + b = 6 + 233 = c = 239 in decimal: (1e-8), iters: 1000, time: 226.7673ms, avg: 0.2268ms
          out_u8x4: a + b = 6 + 233 = c = 239 in decimal: (1e-8), iters: 1000, time: 168.6730ms, avg: 0.1687ms
         out_u8x4v: a + b = 6 + 233 = c = 239 in decimal: (1e-8), iters: 1000, time: 168.6416ms, avg: 0.1686ms
     out_u8x16pack: a + b = 6 + 233 = c = 239 in decimal: (1e-8), iters: 1000, time: 168.6718ms, avg: 0.1687ms
      out_u8_torch: a + b = 6 + 233 = c = 239 in decimal: (1e-8), iters: 1000, time: 168.8669ms, avg: 0.1689ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=1024
            out_u8: a + b = 111 + 229 = c = 84 in decimal: (1e-8), iters: 1000, time: 10.7791ms, avg: 0.0108ms
          out_u8x4: a + b = 111 + 229 = c = 84 in decimal: (1e-8), iters: 1000, time: 6.8896ms, avg: 0.0069ms
         out_u8x4v: a + b = 111 + 229 = c = 84 in decimal: (1e-8), iters: 1000, time: 6.8576ms, avg: 0.0069ms
     out_u8x16pack: a + b = 111 + 229 = c = 84 in decimal: (1e-8), iters: 1000, time: 6.8560ms, avg: 0.0069ms
      out_u8_torch: a + b = 111 + 229 = c = 84 in decimal: (1e-8), iters: 1000, time: 5.7929ms, avg: 0.0058ms
-------------------------------------------------------------------------------------
           out_f32: a + b = 2.2534 + 0.9854 = c = 3.2387 in decimal: (1e-8), iters: 1000, time: 32.6576ms, avg: 0.0327ms
         out_f32x4: a + b = 2.2534 + 0.9854 = c = 3.2387 in decimal: (1e-8), iters: 1000, time: 31.7428ms, avg: 0.0317ms
     out_f32_torch: a + b = 2.2534 + 0.9854 = c = 3.2387 in decimal: (1e-8), iters: 1000, time: 31.5349ms, avg: 0.0315ms
-------------------------------------------------------------------------------------
           out_f16: a + b = 2.2539 + 0.9854 = c = 3.2383 in decimal: (1e-7), iters: 1000, time: 17.0259ms, avg: 0.0170ms
         out_f16x2: a + b = 2.2539 + 0.9854 = c = 3.2383 in decimal: (1e-7), iters: 1000, time: 15.9445ms, avg: 0.0159ms
         out_f16x8: a + b = 2.2539 + 0.9854 = c = 3.2383 in decimal: (1e-7), iters: 1000, time: 16.0732ms, avg: 0.0161ms
     out_f16x8pack: a + b = 2.2539 + 0.9854 = c = 3.2383 in decimal: (1e-7), iters: 1000, time: 16.1059ms, avg: 0.0161ms
     out_f16_torch: a + b = 2.2539 + 0.9854 = c = 3.2383 in decimal: (1e-7), iters: 1000, time: 15.9354ms, avg: 0.0159ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=2048
            out_u8: a + b = 120 + 151 = c = 15 in decimal: (1e-8), iters: 1000, time: 23.1173ms, avg: 0.0231ms
          out_u8x4: a + b = 120 + 151 = c = 15 in decimal: (1e-8), iters: 1000, time: 16.2942ms, avg: 0.0163ms
         out_u8x4v: a + b = 120 + 151 = c = 15 in decimal: (1e-8), iters: 1000, time: 16.2742ms, avg: 0.0163ms
     out_u8x16pack: a + b = 120 + 151 = c = 15 in decimal: (1e-8), iters: 1000, time: 16.3052ms, avg: 0.0163ms
      out_u8_torch: a + b = 120 + 151 = c = 15 in decimal: (1e-8), iters: 1000, time: 16.1281ms, avg: 0.0161ms
-------------------------------------------------------------------------------------
           out_f32: a + b = -0.9584 + 1.6549 = c = 0.6966 in decimal: (1e-8), iters: 1000, time: 62.5606ms, avg: 0.0626ms
         out_f32x4: a + b = -0.9584 + 1.6549 = c = 0.6966 in decimal: (1e-8), iters: 1000, time: 61.7137ms, avg: 0.0617ms
     out_f32_torch: a + b = -0.9584 + 1.6549 = c = 0.6966 in decimal: (1e-8), iters: 1000, time: 61.1970ms, avg: 0.0612ms
-------------------------------------------------------------------------------------
           out_f16: a + b = -0.9585 + 1.6553 = c = 0.6968 in decimal: (1e-7), iters: 1000, time: 31.9698ms, avg: 0.0320ms
         out_f16x2: a + b = -0.9585 + 1.6553 = c = 0.6968 in decimal: (1e-7), iters: 1000, time: 32.8059ms, avg: 0.0328ms
         out_f16x8: a + b = -0.9585 + 1.6553 = c = 0.6968 in decimal: (1e-7), iters: 1000, time: 31.9541ms, avg: 0.0320ms
     out_f16x8pack: a + b = -0.9585 + 1.6553 = c = 0.6968 in decimal: (1e-7), iters: 1000, time: 32.0687ms, avg: 0.0321ms
     out_f16_torch: a + b = -0.9585 + 1.6553 = c = 0.6968 in decimal: (1e-7), iters: 1000, time: 31.9309ms, avg: 0.0319ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=4096
            out_u8: a + b = 81 + 11 = c = 92 in decimal: (1e-8), iters: 1000, time: 41.1608ms, avg: 0.0412ms
          out_u8x4: a + b = 81 + 11 = c = 92 in decimal: (1e-8), iters: 1000, time: 32.5456ms, avg: 0.0325ms
         out_u8x4v: a + b = 81 + 11 = c = 92 in decimal: (1e-8), iters: 1000, time: 32.6149ms, avg: 0.0326ms
     out_u8x16pack: a + b = 81 + 11 = c = 92 in decimal: (1e-8), iters: 1000, time: 32.5940ms, avg: 0.0326ms
      out_u8_torch: a + b = 81 + 11 = c = 92 in decimal: (1e-8), iters: 1000, time: 32.8138ms, avg: 0.0328ms
-------------------------------------------------------------------------------------
           out_f32: a + b = 0.0881 + -1.3509 = c = -1.2627 in decimal: (1e-8), iters: 1000, time: 121.4547ms, avg: 0.1215ms
         out_f32x4: a + b = 0.0881 + -1.3509 = c = -1.2627 in decimal: (1e-8), iters: 1000, time: 121.0585ms, avg: 0.1211ms
     out_f32_torch: a + b = 0.0881 + -1.3509 = c = -1.2627 in decimal: (1e-8), iters: 1000, time: 120.6727ms, avg: 0.1207ms
-------------------------------------------------------------------------------------
           out_f16: a + b = 0.0881 + -1.3506 = c = -1.2627 in decimal: (1e-7), iters: 1000, time: 62.1738ms, avg: 0.0622ms
         out_f16x2: a + b = 0.0881 + -1.3506 = c = -1.2627 in decimal: (1e-7), iters: 1000, time: 62.4070ms, avg: 0.0624ms
         out_f16x8: a + b = 0.0881 + -1.3506 = c = -1.2627 in decimal: (1e-7), iters: 1000, time: 61.6868ms, avg: 0.0617ms
     out_f16x8pack: a + b = 0.0881 + -1.3506 = c = -1.2627 in decimal: (1e-7), iters: 1000, time: 62.0151ms, avg: 0.0620ms
     out_f16_torch: a + b = 0.0881 + -1.3506 = c = -1.2627 in decimal: (1e-7), iters: 1000, time: 63.1702ms, avg: 0.0632ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=2048, W=46000
            out_u8: a + b = 203 + 110 = c = 57 in decimal: (1e-8), iters: 1000, time: 450.4614ms, avg: 0.4505ms
          out_u8x4: a + b = 203 + 110 = c = 57 in decimal: (1e-8), iters: 1000, time: 333.3266ms, avg: 0.3333ms
         out_u8x4v: a + b = 203 + 110 = c = 57 in decimal: (1e-8), iters: 1000, time: 333.5369ms, avg: 0.3335ms
     out_u8x16pack: a + b = 203 + 110 = c = 57 in decimal: (1e-8), iters: 1000, time: 333.4730ms, avg: 0.3335ms
      out_u8_torch: a + b = 203 + 110 = c = 57 in decimal: (1e-8), iters: 1000, time: 334.5554ms, avg: 0.3346ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1024
            out_u8: a + b = 137 + 245 = c = 126 in decimal: (1e-8), iters: 1000, time: 22.4402ms, avg: 0.0224ms
          out_u8x4: a + b = 137 + 245 = c = 126 in decimal: (1e-8), iters: 1000, time: 16.3550ms, avg: 0.0164ms
         out_u8x4v: a + b = 137 + 245 = c = 126 in decimal: (1e-8), iters: 1000, time: 16.3422ms, avg: 0.0163ms
     out_u8x16pack: a + b = 137 + 245 = c = 126 in decimal: (1e-8), iters: 1000, time: 16.4635ms, avg: 0.0165ms
      out_u8_torch: a + b = 137 + 245 = c = 126 in decimal: (1e-8), iters: 1000, time: 16.1643ms, avg: 0.0162ms
-------------------------------------------------------------------------------------
           out_f32: a + b = 2.0152 + -1.8069 = c = 0.2083 in decimal: (1e-8), iters: 1000, time: 62.1994ms, avg: 0.0622ms
         out_f32x4: a + b = 2.0152 + -1.8069 = c = 0.2083 in decimal: (1e-8), iters: 1000, time: 61.4374ms, avg: 0.0614ms
     out_f32_torch: a + b = 2.0152 + -1.8069 = c = 0.2083 in decimal: (1e-8), iters: 1000, time: 61.2383ms, avg: 0.0612ms
-------------------------------------------------------------------------------------
           out_f16: a + b = 2.0156 + -1.8066 = c = 0.209 in decimal: (1e-7), iters: 1000, time: 31.8248ms, avg: 0.0318ms
         out_f16x2: a + b = 2.0156 + -1.8066 = c = 0.209 in decimal: (1e-7), iters: 1000, time: 32.7740ms, avg: 0.0328ms
         out_f16x8: a + b = 2.0156 + -1.8066 = c = 0.209 in decimal: (1e-7), iters: 1000, time: 31.9395ms, avg: 0.0319ms
     out_f16x8pack: a + b = 2.0156 + -1.8066 = c = 0.209 in decimal: (1e-7), iters: 1000, time: 32.4457ms, avg: 0.0324ms
     out_f16_torch: a + b = 2.0156 + -1.8066 = c = 0.209 in decimal: (1e-7), iters: 1000, time: 33.0467ms, avg: 0.0330ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=2048
            out_u8: a + b = 226 + 116 = c = 86 in decimal: (1e-8), iters: 1000, time: 41.8630ms, avg: 0.0419ms
          out_u8x4: a + b = 226 + 116 = c = 86 in decimal: (1e-8), iters: 1000, time: 32.6352ms, avg: 0.0326ms
         out_u8x4v: a + b = 226 + 116 = c = 86 in decimal: (1e-8), iters: 1000, time: 32.6009ms, avg: 0.0326ms
     out_u8x16pack: a + b = 226 + 116 = c = 86 in decimal: (1e-8), iters: 1000, time: 32.7020ms, avg: 0.0327ms
      out_u8_torch: a + b = 226 + 116 = c = 86 in decimal: (1e-8), iters: 1000, time: 32.9227ms, avg: 0.0329ms
-------------------------------------------------------------------------------------
           out_f32: a + b = 0.114 + 1.8618 = c = 1.9758 in decimal: (1e-8), iters: 1000, time: 121.2652ms, avg: 0.1213ms
         out_f32x4: a + b = 0.114 + 1.8618 = c = 1.9758 in decimal: (1e-8), iters: 1000, time: 120.9221ms, avg: 0.1209ms
     out_f32_torch: a + b = 0.114 + 1.8618 = c = 1.9758 in decimal: (1e-8), iters: 1000, time: 120.5385ms, avg: 0.1205ms
-------------------------------------------------------------------------------------
           out_f16: a + b = 0.114 + 1.8613 = c = 1.9756 in decimal: (1e-7), iters: 1000, time: 61.6527ms, avg: 0.0617ms
         out_f16x2: a + b = 0.114 + 1.8613 = c = 1.9756 in decimal: (1e-7), iters: 1000, time: 62.1755ms, avg: 0.0622ms
         out_f16x8: a + b = 0.114 + 1.8613 = c = 1.9756 in decimal: (1e-7), iters: 1000, time: 61.7774ms, avg: 0.0618ms
     out_f16x8pack: a + b = 0.114 + 1.8613 = c = 1.9756 in decimal: (1e-7), iters: 1000, time: 62.2694ms, avg: 0.0623ms
     out_f16_torch: a + b = 0.114 + 1.8613 = c = 1.9756 in decimal: (1e-7), iters: 1000, time: 61.9473ms, avg: 0.0619ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096
            out_u8: a + b = 53 + 139 = c = 192 in decimal: (1e-8), iters: 1000, time: 81.8100ms, avg: 0.0818ms
          out_u8x4: a + b = 53 + 139 = c = 192 in decimal: (1e-8), iters: 1000, time: 62.0468ms, avg: 0.0620ms
         out_u8x4v: a + b = 53 + 139 = c = 192 in decimal: (1e-8), iters: 1000, time: 62.0065ms, avg: 0.0620ms
     out_u8x16pack: a + b = 53 + 139 = c = 192 in decimal: (1e-8), iters: 1000, time: 62.0806ms, avg: 0.0621ms
      out_u8_torch: a + b = 53 + 139 = c = 192 in decimal: (1e-8), iters: 1000, time: 62.3813ms, avg: 0.0624ms
-------------------------------------------------------------------------------------
           out_f32: a + b = -0.6722 + 0.9779 = c = 0.3057 in decimal: (1e-8), iters: 1000, time: 239.7418ms, avg: 0.2397ms
         out_f32x4: a + b = -0.6722 + 0.9779 = c = 0.3057 in decimal: (1e-8), iters: 1000, time: 239.2433ms, avg: 0.2392ms
     out_f32_torch: a + b = -0.6722 + 0.9779 = c = 0.3057 in decimal: (1e-8), iters: 1000, time: 238.6398ms, avg: 0.2386ms
-------------------------------------------------------------------------------------
           out_f16: a + b = -0.6724 + 0.978 = c = 0.3057 in decimal: (1e-7), iters: 1000, time: 121.6006ms, avg: 0.1216ms
         out_f16x2: a + b = -0.6724 + 0.978 = c = 0.3057 in decimal: (1e-7), iters: 1000, time: 121.2089ms, avg: 0.1212ms
         out_f16x8: a + b = -0.6724 + 0.978 = c = 0.3057 in decimal: (1e-7), iters: 1000, time: 120.7018ms, avg: 0.1207ms
     out_f16x8pack: a + b = -0.6724 + 0.978 = c = 0.3057 in decimal: (1e-7), iters: 1000, time: 121.3834ms, avg: 0.1214ms
     out_f16_torch: a + b = -0.6724 + 0.978 = c = 0.3057 in decimal: (1e-7), iters: 1000, time: 121.9058ms, avg: 0.1219ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=46000
            out_u8: a + b = 222 + 37 = c = 3 in decimal: (1e-8), iters: 1000, time: 953.9018ms, avg: 0.9539ms
          out_u8x4: a + b = 222 + 37 = c = 3 in decimal: (1e-8), iters: 1000, time: 674.7601ms, avg: 0.6748ms
         out_u8x4v: a + b = 222 + 37 = c = 3 in decimal: (1e-8), iters: 1000, time: 674.6953ms, avg: 0.6747ms
     out_u8x16pack: a + b = 222 + 37 = c = 3 in decimal: (1e-8), iters: 1000, time: 674.9048ms, avg: 0.6749ms
      out_u8_torch: a + b = 222 + 37 = c = 3 in decimal: (1e-8), iters: 1000, time: 669.8868ms, avg: 0.6699ms
-------------------------------------------------------------------------------------
```
