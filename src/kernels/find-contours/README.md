# FindContours

## 介绍

包含以下内容：

- [x] find_contours (2D 共享内存邻域编码 + 自适应 Pass 2a (<=352 步) / 纯长边图 5^k 指针跳跃 Pass 2b + Warp-int4 direct_b + GPU 指针跳跃解析层级，100% 比特精确对齐 cv2.findContours 全模式与压缩)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 find_contours.py
```

输出：

```
[PASS] Edge cases (10x8=80) + 100 random dense matrices (100x8=800) 100% bit-exact vs cv2.findContours!
-------------------------------------------------------------------------------------
                                   H=1024, W=1024, kind=blobs
                RETR_LIST_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     34, pts:    6533, iters: 100, gpu_avg: 0.6318ms, cv_avg: 0.6027ms, speedup: 0.95x
                  RETR_LIST_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     34, pts:   13947, iters: 100, gpu_avg: 0.6313ms, cv_avg: 0.5766ms, speedup: 0.91x
                RETR_TREE_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     34, pts:    6533, iters: 100, gpu_avg: 0.6443ms, cv_avg: 0.5868ms, speedup: 0.91x
                  RETR_TREE_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     34, pts:   13947, iters: 100, gpu_avg: 0.6423ms, cv_avg: 0.6581ms, speedup: 1.02x
               RETR_CCOMP_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     34, pts:    6533, iters: 100, gpu_avg: 0.6430ms, cv_avg: 0.5515ms, speedup: 0.86x
                 RETR_CCOMP_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     34, pts:   13947, iters: 100, gpu_avg: 0.6367ms, cv_avg: 0.5711ms, speedup: 0.90x
            RETR_EXTERNAL_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     16, pts:    5893, iters: 100, gpu_avg: 0.6231ms, cv_avg: 0.5472ms, speedup: 0.88x
              RETR_EXTERNAL_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     16, pts:   12786, iters: 100, gpu_avg: 0.6245ms, cv_avg: 0.5681ms, speedup: 0.91x
-------------------------------------------------------------------------------------
                                   H=1024, W=1024, kind=dense70
                RETR_LIST_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  57094, pts:  389976, iters: 20, gpu_avg: 0.5844ms, cv_avg: 95.1273ms, speedup: 162.76x
                  RETR_LIST_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  57094, pts:  467375, iters: 20, gpu_avg: 0.5781ms, cv_avg: 95.1942ms, speedup: 164.67x
                RETR_TREE_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  57094, pts:  389976, iters: 20, gpu_avg: 1.4800ms, cv_avg: 261.6876ms, speedup: 176.82x
                  RETR_TREE_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  57094, pts:  467375, iters: 20, gpu_avg: 1.4642ms, cv_avg: 254.9870ms, speedup: 174.15x
               RETR_CCOMP_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  57094, pts:  389976, iters: 20, gpu_avg: 1.4782ms, cv_avg: 120.3648ms, speedup: 81.43x
                 RETR_CCOMP_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  57094, pts:  467375, iters: 20, gpu_avg: 1.4834ms, cv_avg: 120.2925ms, speedup: 81.09x
            RETR_EXTERNAL_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  49499, pts:  355128, iters: 20, gpu_avg: 1.0105ms, cv_avg: 76.7893ms, speedup: 75.99x
              RETR_EXTERNAL_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:  49499, pts:  430717, iters: 20, gpu_avg: 1.0084ms, cv_avg: 77.2550ms, speedup: 76.61x
-------------------------------------------------------------------------------------
                                   H=2048, W=2048, kind=blobs
                RETR_LIST_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    107, pts:   17233, iters: 100, gpu_avg: 0.8454ms, cv_avg: 1.4045ms, speedup: 1.66x
                  RETR_LIST_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    107, pts:   34428, iters: 100, gpu_avg: 0.8533ms, cv_avg: 1.4531ms, speedup: 1.70x
                RETR_TREE_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    107, pts:   17233, iters: 100, gpu_avg: 0.8879ms, cv_avg: 1.4061ms, speedup: 1.58x
                  RETR_TREE_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    107, pts:   34428, iters: 100, gpu_avg: 0.8842ms, cv_avg: 1.4317ms, speedup: 1.62x
               RETR_CCOMP_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    107, pts:   17233, iters: 100, gpu_avg: 0.8890ms, cv_avg: 1.3945ms, speedup: 1.57x
                 RETR_CCOMP_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    107, pts:   34428, iters: 100, gpu_avg: 0.8850ms, cv_avg: 1.4490ms, speedup: 1.64x
            RETR_EXTERNAL_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     99, pts:   17008, iters: 100, gpu_avg: 0.8957ms, cv_avg: 1.3843ms, speedup: 1.55x
              RETR_EXTERNAL_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:     99, pts:   34005, iters: 100, gpu_avg: 0.8889ms, cv_avg: 1.4199ms, speedup: 1.60x
-------------------------------------------------------------------------------------
                                   H=4096, W=4096, kind=blobs
                RETR_LIST_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    172, pts:   26350, iters: 100, gpu_avg: 1.2281ms, cv_avg: 4.5565ms, speedup: 3.71x
                  RETR_LIST_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    172, pts:   50829, iters: 100, gpu_avg: 1.2253ms, cv_avg: 4.6370ms, speedup: 3.78x
                RETR_TREE_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    172, pts:   26350, iters: 100, gpu_avg: 1.2556ms, cv_avg: 4.4674ms, speedup: 3.56x
                  RETR_TREE_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    172, pts:   50829, iters: 100, gpu_avg: 1.2524ms, cv_avg: 4.6750ms, speedup: 3.73x
               RETR_CCOMP_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    172, pts:   26350, iters: 100, gpu_avg: 1.2543ms, cv_avg: 4.4642ms, speedup: 3.56x
                 RETR_CCOMP_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    172, pts:   50829, iters: 100, gpu_avg: 1.2540ms, cv_avg: 4.6499ms, speedup: 3.71x
            RETR_EXTERNAL_SIMPLE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    162, pts:   26304, iters: 100, gpu_avg: 1.2549ms, cv_avg: 4.4764ms, speedup: 3.57x
              RETR_EXTERNAL_NONE: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, contours:    162, pts:   50779, iters: 100, gpu_avg: 1.2518ms, cv_avg: 4.6210ms, speedup: 3.69x
```
