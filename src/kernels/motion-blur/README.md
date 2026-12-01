# MotionBlur

## 介绍

包含以下内容：

- [x] motion_blur (运动模糊核生成与卷积核函数)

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
                                        H=4096, W=4096, angle=83 K=10, ch=1
kernel
(11, 3)
              motion_blur: passed: 1e0, 1e-1: 49.8%, 1e-3: 49.8%, 1e-6: 49.8%, max_diff: 1.0, iters: 1000, time: 784.3795ms, avg: 0.7844ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, angle=-23 K=30, ch=1
kernel
(13, 29)
              motion_blur: passed: 1e0, 1e-1: 50.2%, 1e-3: 50.2%, 1e-6: 50.2%, max_diff: 1.0, iters: 1000, time: 6152.3933ms, avg: 6.1524ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, angle=-80 K=50, ch=1
kernel
(51, 11)
              motion_blur: passed: 1e0, 1e-1: 49.2%, 1e-3: 49.2%, 1e-6: 49.2%, max_diff: 1.0, iters: 1000, time: 9344.4903ms, avg: 9.3445ms
```
