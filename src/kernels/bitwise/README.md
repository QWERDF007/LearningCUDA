# Bitwise

## 介绍

包含以下内容：
- [x] bitwise_and_uint8_t
- [x] bitwise_and_u8x4_uint8_t
- [x] bitwise_and_vec_uint8_t
- [x] bitwise_or_uint8_t
- [x] bitwise_xor_uint8_t
- [x] bitwise_not_uint8_t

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
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.6177ms, avg: 0.0146ms
         bitwise_and_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9.9385ms, avg: 0.0099ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9.9552ms, avg: 0.0100ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.5612ms, avg: 0.0146ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.7150ms, avg: 0.0147ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9.1953ms, avg: 0.0092ms
-------------------------------------------------------------------------------------
                                        H=1773, W=1367, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.0106ms, avg: 0.0280ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.3720ms, avg: 0.0284ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.0902ms, avg: 0.0281ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.0993ms, avg: 0.0281ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 20.1869ms, avg: 0.0202ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=1773, W=4096, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 39.1450ms, avg: 0.0391ms
         bitwise_and_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.8424ms, avg: 0.0288ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.7743ms, avg: 0.0288ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.7880ms, avg: 0.0368ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 36.3152ms, avg: 0.0363ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 32.7060ms, avg: 0.0327ms
-------------------------------------------------------------------------------------
                                        H=1773, W=4096, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.1678ms, avg: 0.0792ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 81.1651ms, avg: 0.0812ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.0823ms, avg: 0.0791ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 79.1590ms, avg: 0.0792ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 54.4431ms, avg: 0.0544ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=1367, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.6984ms, avg: 0.0287ms
         bitwise_and_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.1879ms, avg: 0.0232ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 23.1209ms, avg: 0.0231ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.6312ms, avg: 0.0286ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.7111ms, avg: 0.0287ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 25.6763ms, avg: 0.0257ms
-------------------------------------------------------------------------------------
                                        H=4096, W=1367, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.5566ms, avg: 0.0616ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.6314ms, avg: 0.0626ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.4853ms, avg: 0.0615ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 61.5175ms, avg: 0.0615ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 42.4590ms, avg: 0.0425ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=1
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.0639ms, avg: 0.0821ms
         bitwise_and_u8x4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.4661ms, avg: 0.0625ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 62.4497ms, avg: 0.0624ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1280ms, avg: 0.0821ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 82.1648ms, avg: 0.0822ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 73.1115ms, avg: 0.0731ms
-------------------------------------------------------------------------------------
                                        H=4096, W=4096, ch=3
              bitwise_and: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 181.7789ms, avg: 0.1818ms
          bitwise_and_vec: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 185.2427ms, avg: 0.1852ms
               bitwise_or: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 181.7451ms, avg: 0.1817ms
              bitwise_xor: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 181.7579ms, avg: 0.1818ms
              bitwise_not: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 123.4169ms, avg: 0.1234ms
-------------------------------------------------------------------------------------
```
