# LearningCUDA

高性能图像处理与通用 GPU 算子实验室，同时提供 **原生 CUDA C++（全量 30 算子，严格对齐 OpenCV 精度）** 与 **TileLang 0.1.16（6 组深度调优核心算子，Python + C++ 双宿主对接）** 两套独立并行实现。

---

## 目录结构

```text
LearningCUDA/
├── README.md
├── docs/reports/                 # 历史全量优化、精度对齐与 TileLang 调优对比归档报告
├── scripts/
│   └── run_all.py                # 统一 CLI 验证/基准入口 (--backend cuda|tl-py|tl-cpp|tl-v1|all)
├── src/                          # 核心源码层
│   ├── common/                   # CUDA 公共头 (common.cuh, border.cuh, saturate.cuh) 与 PyTorch 扩展加载器 (helper.py)
│   ├── cuda/                     # 30 个原生 CUDA 算子 (.cu + 算子 README.md)
│   └── tilelang/                 # 6 个 TileLang v2 深度调优核定义 + archive_v1/ 初版历史归档
└── examples/                     # 示例与基准层（按后端清晰分离）
    ├── cuda/                     # 30 个原生 CUDA PyBind11 测试与 OpenCV 精度对齐脚本
    └── tilelang/
        ├── python/               # 6 个 TileLang v2 Python JIT 示例与对比脚本
        └── cpp/                  # 6 个 TileLang v2 C++ 宿主实现 (TVM-FFI .so + 独立 .cubin cuLaunchKernel)
```

---

## 环境说明

- **原生 CUDA 算子**：PyTorch + CUDA 11.8（C++17）、OpenCV 4.x、`TORCH_CUDA_ARCH_LIST=Ampere`（RTX 3090 实测）。
- **TileLang（`/data4/anaconda/envs/dhe`）**：`tilelang==0.1.16`、`apache-tvm-ffi==0.1.12`，JIT 模板编译自动切换 `/usr/local/cuda-12.0` + `gxx_linux-64=11.2.0`（`-std=c++20`），通过 [bench_utils.py](src/tilelang/bench_utils.py) 与原生 CUDA 11.8 基线安全隔离共存。

---

## 快速开始

```bash
# 查看可运行算子列表（不实际执行）
python scripts/run_all.py --backend all --dry-run

# 1. 运行全部 30 个原生 CUDA 算子测试（或 --filter 筛选单个）
python scripts/run_all.py --backend cuda
python scripts/run_all.py --backend cuda --filter blur

# 2. 运行全部 6 个 TileLang v2 Python 示例
python scripts/run_all.py --backend tl-py

# 3. 运行全部 6 个 TileLang v2 C++ 对齐示例 (tvm_ffi .so + .cubin)
python scripts/run_all.py --backend tl-cpp

# 4. 查验归档的 TileLang v1 初版基线
python scripts/run_all.py --backend tl-v1
```

---

## 实测亮点与归档报告

- **原生 CUDA 30 算子精简优化与 `findContours` v2**：详见 [01_cuda_29ops_and_find_contours.md](docs/reports/01_cuda_29ops_and_find_contours.md)（`findContours` 较 OpenCV 最高提速 **176.82x**，全量 `1e-8 (0%)` 对齐）。
- **TileLang v1 vs v2 深度调优 vs 原生 CUDA**：详见 [02_tilelang_v1_vs_v2_benchmark.md](docs/reports/02_tilelang_v1_vs_v2_benchmark.md)（`u8` 转置 **1.09x**、持久 CTA `histogram` **1.30x**、`blur K=15` **1.53x**、`findContours K1` v2 提速 v1 **1.88x**）。
