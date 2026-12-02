# TileLang 深度调优与多后端对比报告（v1 归档 vs v2 调优 vs 原生 CUDA）

> 运行环境：`tilelang==0.1.16` + `/usr/local/cuda-12.0` + `gxx_linux-64=11.2.0` (`-std=c++20`)，对比基准为 `CUDA 11.8 + C++17` 原生核函数，硬件 `NVIDIA GeForce RTX 3090`。  
> 相关目录：[src/tilelang/](../../src/tilelang/) | [archive_v1/](../../src/tilelang/archive_v1/) | [examples/tilelang/python/](../../examples/tilelang/python/) | [examples/tilelang/cpp/](../../examples/tilelang/cpp/)

---

## 1. v1 初版 vs v2 深度调优 vs 原生 CUDA 实测对比

| 算子与场景 | 原生 CUDA | TileLang v1 (归档) | TileLang v2 (深度调优) | v2 vs CUDA | 核心调优原语与 Codegen 实证 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`mat-transpose` `4096x46000 f32`** | `2.0277 ms` | `2.0357 ms` | **`1.8380 ms`** (`TL-Dyn`: `1.8679ms`) | **`1.10x`** | `T.transpose` + `T.copy` + `T.use_swizzle(8)` (`32x64, 128t`)；Codegen `float4=6, swizzle=1` |
| **`mat-transpose` `4096x46000 u8`** | `0.5258 ms` | `1.3475 ms` (`0.39x`) | **`0.4823 ms`** (`C++-A`: `0.4846` / `C++-B`: `0.4855ms`) | **`1.09x`** | 静态 shape + `T.copy` + `T.transpose` 自动生成 `uint4=6` 128-bit 读写（较 v1 提速 **2.79x**），`1e-8 (0%)` |
| **`mat-transpose` `4091x4093 f32/u8`** | `0.1670` / `0.0506 ms` | `0.1677` / `0.0502 ms` | `0.1677` / `0.0523 ms` (`panel=0`) | `1.00x` / `0.97x` | 素数非对齐维度自动优选 `panel=0` 无 swizzle 分块 |
| **`reduce` `1024x4096` -> `40961x4096`** | `0.0424` / `0.1343` / `1.2365 ms` | `0.0503` / `0.1525` / `1.2484 ms` | `0.0431` / **`0.1303`** / **`1.1950 ms`** (`2stage`)<br>`0.0428` / `0.1410` / **`1.2210 ms`** (`Atomic`) | **`0.98x ~ 1.03x`** | `T.dynamic("N")` 单编译通用全尺度 + 内区无分支生成 `float4=2`；单核 `T.atomic_add(float64)` 省去 Stage2 |
| **`blur` `4096x4096 K=9 ch=3 u8`** | **`0.6044 ms`** | `0.6343 ms` (`0.95x`) | `0.6513 ms` (`TL-Dyn`) | `0.93x` | 实测 2D SMEM halo 因 3 通道 bank 冲突降至 `0.6794ms`，改用 `V_STEP=4` 垂直寄存器复用（零 SMEM/sync）回升至 `0.6513ms` |
| **`blur` `4096x4096 K=15 ch=1 u8/f32`** | `0.3843` / `0.4376 ms` | `0.2759` / `0.3495 ms` | **`0.2516` / `0.3378 ms`** | **`1.53x` / `1.30x`** | `V_STEP=4` 垂直寄存器复用减少约 3x `Tmp` 全局读，`1e-8 / 1e-6 (0%)` |
| **`histogram` `4096x4096 u8`** | `0.0346 ms` | `0.0510 ms` (`0.68x`) | **`0.0267 ms`** (`gx=656`, `TL-Dyn`) | **`1.30x`** | 持久 CTA 跨步 + `T.vectorized(16)` 触发 `uint4=2` + Warp 私有共享直方图 `(8, 256)`，较 v1 提速 **1.91x** |
| **`gaussian-blur` `K=5/9 ch=3`, `K=15 ch=1`** | `0.0419` / `0.1600` / `0.6815 ms` | `0.0420` / `0.1663 ms` / — | `0.0431` / `0.1702` / **`0.6732 ms`** (SMEM `K=15`: `0.4550ms` `1.50x`) | `0.97x` / `0.94x` / `1.01x` (`1.50x`) | `CH=3` 寄存器 `V_STEP=4` 对齐 `1e-8 (0%)`；`K=15 ch=1 float64` 用 `T.nearbyint` 对齐 CUDA 精度 |
| **`find-contours` Kernel 1 (`1024x1024 dense70`)** | 全流程 `LIST=0.5740 / TREE=1.5695ms` | `0.0495 ms` (`scalar atomic`) | **`0.0264 ms`** (`ballot+popc+shfl`, `TL-Dyn`) | **`1.88x` vs v1** | `T.ballot_sync` (`ballot=2`) + `T.popcount` + `T.shfl_sync` (`shfl=1`) 32x 原子压缩，掩码/排序键 **100% 精确** |
| **`find-contours` Pass 2a + Hybrid** | CUDA 全流程 `1.2598~1.5695ms` | 无法编写 | Pass 2a (`T.While`): `0.2145ms` (`1k`) / `0.1035ms` (`4k`)<br>`T.CUDASourceCodeKernel` 验证通过 | — | `T.While` 编写 Moore 状态机 + `T.CUDASourceCodeKernel` 直接内联原生 CUDA 稀疏图指针跳跃 |

---

## 2. 核心工程发现与避坑总结

1. **TileLang 高级原语可追平并反超手写 CUDA**：
   - `T.copy` + `T.transpose` + `T.use_swizzle` 将 `u8` 大矩阵转置从 `0.39x` 拉升至 **`1.09x`**；
   - 持久 CTA + `T.vectorized(16)` + Warp 私有 SMEM 将 `histogram` 从 `0.68x` 拉升至 **`1.30x`**；
   - `T.ballot_sync` + `T.popcount` + `T.shfl_sync` 将高争用轮廓起点压缩提速 **1.88x**。
2. **`T.dynamic` 与静态特化的权衡**：
   - `T.dynamic("H", "W")` / `T.dynamic("N")` 实现单编译复用全尺度（热缓存加载仅 `0.09~0.25s`）；
   - 但未知对齐会导致编译器保守跳过 128-bit 向量化（`u8` 转置动态 `0.9230ms` vs 静态 `0.4823ms`）并引入 `int64_t` 寻址开销（稀疏 `4096x4096 classify_boundary` 动态 `0.2032ms` vs 静态 `0.1364ms`）。
3. **2D SMEM Halo vs L1 寄存器复用**：
   - RTX 3090 具备 128KB L1 缓存，`CH=3` (`int32`) 分离滤波强行用 2D SMEM 会引发 3 通道 bank 冲突与同步税；改用 **4 行垂直寄存器复用（`V_STEP=4`）** 全面更优，而单通道大核（`K=15 ch=1 float64`）使用 SMEM Halo 可达 **`1.50x`** 加速。
4. **C++ 部署两条工业级集成路径**：
   - **`C++-B`（`export_library(".so")` + `tvm::ffi::Module::LoadFromFile`）**：全 6 算子通用，免受 TileLang 底层按字母序重排形参与 swizzle 网格变化影响；注意在 C++ 扩展中将 `<tvm/ffi/...>` 置于 `<torch/extension.h>` 之前避免 DLPack 版本冲突。
   - **`C++-A`（独立 `.cubin` + `cuLaunchKernel`）**：零 TVM 运行时依赖，但需遵循 TileLang lower 后的字母序形参排列与动态 `extern __shared__` 大小。
