# 原生 CUDA 全量算子优化、精简与 OpenCV 精度对齐报告（归档）

> 运行环境：`NVIDIA GeForce RTX 3090`（`TORCH_CUDA_ARCH_LIST=Ampere`）、`Intel Core i9-9900K`、`PyTorch 2.5.1 + CUDA 11.8 + OpenCV 4.11.0`。  
> 对应源码目录：[src/cuda/](../../src/cuda/) 与 [examples/cuda/](../../examples/cuda/)。

---

## 1. 优化目标与统一标准

1. **最优唯一保留**：全仓全部 CUDA 算子中（共 30 个可运行算子目录），每种算子 / 数据类型 / 插值或阈值模式仅保留**唯一一个经过 RTX 3090 实测验证的最优核函数实现**，同步精简 `.cu` 核函数、`PYBIND11_MODULE` 绑定、测试脚本与 `README.md`。
2. **OpenCV 精度对齐**：
   - `uint8` / 整型类算子以 `0%`（`1e-8`）或 `max_diff <= 1`（极少数学舍入边界）为基准；
   - `float32` / `float16` 类算子对齐 OpenCV / PyTorch 基准并消除算法级累加/截断误差。

---

## 2. 核心算子升级、性能提升与精度修复亮点

| 算子 | 核心优化与精度修复 | 基线实测 | 优化后实测 | 提升 / 改善 |
| :--- | :--- | :--- | :--- | :--- |
| **blur** | 统一为可分离 1D + 2D `(32, 8)` Block + `__ldg` + 内部无分支均值滤波，剔除 4 个低效/冗余变体 | `4096x4096 K=9 ch=3`:<br>`u8_int32` `9.3765ms`, `sep_float` `3.7953ms` | `u8_sep` `0.8165ms`<br>`f32_sep` `0.9882ms` | **11.5x** vs naive<br>**4.65x** vs `sep_float`，`1e-8` |
| **canny** | 融合 Sobel+Magnitude、改为 `uint8_t` 双阈值状态图、共享内存 Tile 滞后边缘追踪，剔除冗余分配 | `1152x1536`: `2.2053ms`<br>`4608x6144`: `10.836ms` | `1152x1536`: `0.2678ms`<br>`4608x6144`: `3.4661ms` | **8.23x** (`1152x1536`)<br>**3.1x** (`4608x6144`)，`max_diff <= 1.0` |
| **motion-blur** | 重写为稀疏非零核 `(dy, dx, weight)` + 共享内存 2D `(32, 8)` 卷积；修复 Python 侧 `Conv2DFT` 截断为 `np.round` | `K=30`: `6.1524ms`, `50.2%` diff<br>`K=50`: `9.3445ms`, `49.2%` diff | `K=30`: `0.6600ms`<br>`K=50`: `0.9909ms` | **9.3x ~ 9.4x 加速**<br>`49%~50%` 误差降至 **`0%` (`1e-8`)** |
| **morphology** | 实测 `SEP_VEC4_CW_T` 全胜后从 2593 行 / 36 绑定精简至 268 行 / 8 绑定；复合算子转置减半（4->2）+ `__vsubus4` 128-bit 差值 | `MORPH_OPEN`: `4.3352ms`<br>`MORPH_TOPHAT`: `4.4232ms`<br>`MORPH_GRADIENT`: `4.4303ms` | `MORPH_OPEN`: `0.4776ms`<br>`MORPH_TOPHAT`: `0.5361ms`<br>`MORPH_GRADIENT`: `0.6280ms` | **7.05x ~ 9.11x 加速**<br>全 8 个形态学算子均 **`1e-8` (`0%`)** |
| **median-blur** | 统一 `median_blur` 调度：`ksz <= 7` 排序网络/部分选择；`ksz >= 9` 分块 Huang O(1) 滑窗直方图 | `ksz=5 u8 ch=1`: `0.2018ms`<br>`ksz=15 u8 ch=1`: `24.4067ms` | `ksz=5 u8 ch=1`: `0.1893ms`<br>`ksz=15 u8 ch=1`: `2.2470ms` | **`10.86x` (`ksz=15 ch=1`)**<br>全尺寸 `0%` (`1e-8`) |
| **integral** | 行/列前缀和扫描升级（`integral_f32` 采用 `double` 精度累加消除大矩阵误差累积） | `4096x4096 f32`: `4.3966ms` (`max_diff=0.01068`)<br>`u8`: `4.2830ms` | `4096x4096 f32`: `1.1560ms` (`max_diff=0.000122`)<br>`u8`: `0.3269ms` | **87x 精度提升 + 3.8x (`f32`)**<br>**13.1x (`u8`)** |
| **sep-filter2d** | 合并冗余 Laplacian 绑定为融合两遍 `int32` 精确累加后再 `saturate_cast<int16_t>` | `laplacian K=5/7`: `1.08~1.12ms`, `max_diff=32767` | `K=5`: `0.5020ms`<br>`K=7`: `0.6456ms` | **2x 加速**<br>`max_diff=32767` 彻底清零至 **`0%` (`1e-8`)** |
| **edge-detect** | 2D `(32, 8)` `int32` MAC + `gaussian_laplacian` 改用 OpenCV 对齐可分离 `ufixedpoint16` | `gaussian_laplacian`: `max_diff=16.0` (`34.8%`) | 全部 `passed: 1e-8` (`0%`) | 消除 `gaussian_laplacian` `34.8%` 误差 |
| **gaussian-blur** | `ksz <= 9` 采用 `ufixedpoint16` (`scale=256`)；`ksz > 9` (`ksz=15`) 自动回退 `float64` 分离权重 | `ksz=15 u8 ch=3`: `max_diff=2.0` (`21.7%`) | `ksz<=9`: `0%` (`1e-8`)<br>`ksz=15`: `max_diff=1.0` (`2048x2048`) | `ksz<=9` **0 误差**；`ksz=15` 大图最大偏差降至 1 LSB |
| **convert_color** | `BGR2HSV`/`HLS` 引入 256 项 `__constant__` 整数查表；修正 `HSV2BGR [uint8]` 与 `BGR2Lab [float32]` 三线性 LUT | `HSV2BGR [uint8]` `33.4%` diff | `BGR2HSV`: ~2x-3x 加速 (`1e-8`)；`HSV2BGR [uint8]`: `0.238%` (`max_diff=1.0`) | 全面对齐 OpenCV 精度标准 |
| **img-resize** | 36 绑定精简为 12 个 `torch::empty` OpenCV 对齐核；修正 `scale = 1.0 / (dst / src)` 与 `__double2int_rd` | `S=1.3`: `nearest`/`area` 出现 `max_diff=128` (`3%~6%`) | 全部 288 项测试通过：<br>`f32 <= 2.6e-5`, `u8 <= 1.0` | 修复非整数尺度边界跳变，`nearest`/`area up`/`exact` `0%` 误差 |
| **threshold-triangle** | 修复阈值变量 `uint8_t(256)` 溢出回绕为 `0` 的缺陷（改用 `int`） | `2048x46000` / `4096x46000`: `99.6%` 失败 | 全 12 组尺寸 `passed: 1e-8` (`0%`) | 彻底解决最大阈值 `256` 场景误判 |
| **elementwise-subtract** | 精简为 `128bit_sub_u8` (`__vsubus4`) 与 `128bit_sub_f32`，修正 `torch.sub` 无符号回绕基准 | `torch_sub_u8` 溢出 `49.8%` | `sub_u8`/`sub_f32` 全 **`1e-8` (`0%`)** | 对齐 OpenCV 饱和减法 |
| **adaptive-threshold** | 重构为可分离 Mean / Gaussian / Percentage 核，删除慢速 2D 滑窗实现 | 多种重复核函数 | Mean/Gaussian/Percentage 全线最优，`1e-8` | 精简高效、精度对齐 |

其余 Group A/B/D 算子同步完成精简与实测：
- `bitwise` / `change-brightness` / `elementwise-add` / `extract-color` / `get_single_channel` / `mat-transpose` / `sigmoid` / `threshold` / `threshold-otsu`：仅保留 `uint4`/`uchar4`/`float4`/`half2` 向量化及 Warp 优化版本。
- `clahe` / `connected-component` / `equalize-hist` / `histogram`：精简 `histogram` 为 `u8x4_warp` + `i32x4`。
- `reduce`：统一为 `float4` + `float64` Warp-Shuffle 归约 `reduce_sum`。
- `letter-box`：保留唯一最优 `img_letter_box`（54 组尺寸/缩放全部通过）。

---

## 3. `find-contours` 深度性能优化（100% 比特精确对齐 OpenCV）

对应源码：[find_contours.cu](../../src/cuda/find-contours/find_contours.cu) | [find_contours.py](../../examples/cuda/find_contours.py)

### 核心架构升级（v1 -> v2）

1. **自适应双路径周期选举与写出**：
   - **Pass 2a（`FAST_CAP=352`）**：单遍快速闭合/早停，`dense70`（实测最大轮廓长 `310`）等密集短/中轮廓零进入指针跳跃图，`long_count == 0`。
   - **Pass 2b（`> 352` 步超长轮廓）**：剔除短环状态后的紧凑长边图 `E_long`，通过合并 Slab 中的 $5^k$ `pj_cycle_min_kernel` + `pj_prefix_sum_kernel` 完成 $O(\log L)$ 并行选举与坐标直写。
2. **全链路传输与层级计算优化**：
   - `RETR_LIST` 全 GPU 零回传直写；
   - Warp 并行 `int4` 左扫 + GPU 指针跳跃解析层级 + Pinned `ContourWorkspace`。

### 分阶段实测对比（`RETR_TREE + CHAIN_APPROX_SIMPLE`，RTX 3090）

| 测试场景 | v1 耗时 (ms) | v2 耗时 (ms) | v1 -> v2 加速 | 关键阶段变化 |
| :--- | :--- | :--- | :--- | :--- |
| `1024x1024_blobs` (`34` 轮廓) | `2.206 ms` | **`0.681 ms`** | **3.24x** | `k2_elect`: `1.719ms` -> `0.105+0.093+0.098ms` |
| `1024x1024_dense70` (`57,094` 轮廓) | `1.738 ms` | **`1.496 ms`** (`RETR_LIST: 0.578 ms`) | **1.16x** (LIST **1.6x**) | `long=0` 完全跳过 Pass 2b；`cpu`: `1.064ms -> 0.711ms` |
| `4096x4096_blobs` (`155` 轮廓) | `1.328 ms` | **`1.273 ms`** | **1.04x** | 较 OpenCV 提速 **3.56x~3.78x** |
| `dog_otsu` (`576x768`, `2,505` 轮廓) | `2.153 ms` | **`0.755 ms`** | **2.85x** | `k2_elect`: `1.634ms` -> `0.356ms`（含 prep/pj） |
| `dog_canny` (`576x768`, `2,324` 轮廓) | `0.981 ms` | `1.050 ms` | **~0.93x** (较 cv2 **5.59x**) | 长边 `E_long=78,321` 稳定 $O(\log L)$ 收敛 |

- **全量精度对齐**：10 边界样例 × 8 模式 + 100 随机稠密 × 8 模式（**880/880**）+ 4 组全尺寸基准（32 项）全部 `passed: 1e-8`（`0%` 误差）；`1024x1024_dense70` 较 OpenCV（`95.19ms` / `261.69ms`）最高提速 **`176.82x`**。
