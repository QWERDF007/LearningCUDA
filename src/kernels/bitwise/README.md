# Bitwise

## 介绍

包含以下内容：

- [x] bitwise_and_uint8_t / bitwise_or_uint8_t / bitwise_xor_uint8_t / bitwise_not_uint8_t (128-bit uint4 向量化按位运算)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 bitwise.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1773, W=1367, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 8.9083ms, avg: 0.0089ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 8.8801ms, avg: 0.0089ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 8.9107ms, avg: 0.0089ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 2.9228ms, avg: 0.0029ms
-------------------------------------------------------------------------------------
                                        H=1773, W=1367, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.5817ms, avg: 0.0276ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.5998ms, avg: 0.0276ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.5557ms, avg: 0.0276ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.2194ms, avg: 0.0192ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1773, W=4096, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.6551ms, avg: 0.0277ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.6628ms, avg: 0.0277ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.6043ms, avg: 0.0276ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 19.2909ms, avg: 0.0193ms
-------------------------------------------------------------------------------------
                                        H=1773, W=4096, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.9096ms, avg: 0.0789ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.9311ms, avg: 0.0789ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 78.9561ms, avg: 0.0790ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 53.6625ms, avg: 0.0537ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1367, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.5578ms, avg: 0.0216ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.5523ms, avg: 0.0216ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 21.5850ms, avg: 0.0216ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 15.1458ms, avg: 0.0151ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1367, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.4312ms, avg: 0.0614ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.3770ms, avg: 0.0614ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.4109ms, avg: 0.0614ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 41.8813ms, avg: 0.0419ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2919ms, avg: 0.0613ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2249ms, avg: 0.0612ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.2340ms, avg: 0.0612ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.0442ms, avg: 0.0420ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 179.7106ms, avg: 0.1797ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 179.7614ms, avg: 0.1798ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 179.7364ms, avg: 0.1797ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 121.2296ms, avg: 0.1212ms
-------------------------------------------------------------------------------------
```
