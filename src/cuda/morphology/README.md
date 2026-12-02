# Morphology

## 介绍

包含以下内容：

- [x] morphology_erode / morphology_dilate (可分离 1D 共享内存 + uchar4 + 转置写合并最优实现)
- [x] morphology_open / morphology_close / morphology_tophat / morphology_blackhat (转置域直连减少 50% 转置 + 128-bit __vsubus4 差值)
- [x] morphology_gradient / morphology_hitmiss (可分离梯度 + 结构元素击中击不中变换)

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
              MORPH_ERODE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 279.7494ms, avg: 0.2797ms
             MORPH_DILATE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 287.8149ms, avg: 0.2878ms
               MORPH_OPEN: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 477.5808ms, avg: 0.4776ms
              MORPH_CLOSE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 478.3127ms, avg: 0.4783ms
             MORPH_TOPHAT: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 536.1412ms, avg: 0.5361ms
           MORPH_BLACKHAT: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 537.0581ms, avg: 0.5371ms
           MORPH_GRADIENT: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 627.9557ms, avg: 0.6280ms
[[ 0  1  0]
 [-1  1 -1]
 [ 0 -1  0]]
            MORPH_HITMISS: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 317.3289ms, avg: 0.3173ms
```
