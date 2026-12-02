# MotionBlur

## 介绍

包含以下内容：

- [x] motion_blur (稀疏非零核权重压缩 + 共享内存缓存 2D 32x8 卷积)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 motion_blur.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, angle=-15 K=10, ch=1
kernel
(5, 11)
              motion_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 282.0210ms, avg: 0.2820ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, angle=-87 K=30, ch=1
kernel
(31, 3)
              motion_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 660.0268ms, avg: 0.6600ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, angle=77 K=50, ch=1
kernel
(51, 13)
              motion_blur: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 990.8571ms, avg: 0.9909ms
```
