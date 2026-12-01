# EdgeDetect

## 介绍

包含以下内容：

- [x] sobel / scharr / laplacian (2D 32x8 Block + int32 精确累加后 scaleAbs)
- [x] gaussian_laplacian (可分离 OpenCV 对齐 ufixedpoint16 高斯平滑 + Laplacian)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 edge_detect.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, K=1, ch=1
                  sobel x: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 7.9815ms, avg: 0.0080ms
                  sobel y: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 9.2568ms, avg: 0.0093ms
                 sobel xy: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.1976ms, avg: 0.0142ms
                laplacian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.1912ms, avg: 0.0142ms
       gaussian_laplacian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 29.1889ms, avg: 0.0292ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, K=3, ch=1
                  sobel x: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.5061ms, avg: 0.0145ms
                  sobel y: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.4043ms, avg: 0.0144ms
                 sobel xy: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.3995ms, avg: 0.0144ms
                 scharr x: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.2879ms, avg: 0.0143ms
                 scharr y: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.2295ms, avg: 0.0142ms
                laplacian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 14.2019ms, avg: 0.0142ms
       gaussian_laplacian: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 33.2520ms, avg: 0.0333ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, K=5, ch=1
                  sobel x: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.3711ms, avg: 0.0284ms
                  sobel y: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 28.2230ms, avg: 0.0282ms
                 sobel xy: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 27.6873ms, avg: 0.0277ms
-------------------------------------------------------------------------------------
                                        H=1024, W=1024, K=7, ch=1
                  sobel x: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 50.2100ms, avg: 0.0502ms
                  sobel y: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 51.5223ms, avg: 0.0515ms
                 sobel xy: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, iters: 1000, time: 51.1706ms, avg: 0.0512ms
```
