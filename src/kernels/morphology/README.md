# Morphology

## 介绍

包含以下内容：

- [x] erode / dilate (基础版、无分支版、共享内存版)
- [x] erode_separable / dilate_separable (行列分离及共享内存、vec4、转置优化版本)
- [x] morphologyEx (开闭运算、顶帽/黑帽、形态学梯度、击中击不中)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 morphology.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, K=11
[[ 0  1  0]
 [-1  1 -1]
 [ 0 -1  0]]
            MORPH_HITMISS: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 283.0093ms, avg: 0.2830ms
```
