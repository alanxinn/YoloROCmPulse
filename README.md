# YoloTrain-ROCm

[English](README.en.md) | 中文

基于 C++20、HIP、rocBLAS 和 MIOpen 的 AMD GPU 单卡 YOLO 训练与验证引擎。支持 YOLOv8、YOLO11、YOLO26，兼容官方标准 `.pt` 权重。

## 使用

```bash
export PATH="$PWD/bin:$PATH"
yolo checks
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=10 batch=4 device=0
yolo segment train model=yolov8n-seg.pt data=coco8-seg.yaml epochs=5 batch=4
yolo val model=runs/exp/weights/best.safetensors data=coco8.yaml
```

支持检测、实例分割、姿态、旋转框、分类，以及 YOLO26 语义分割和深度。使用 `model=*.yaml` 随机初始化。续训使用 `model=.../last.ckpt resume=True`。常用参数包括 `imgsz`、`batch`、`optimizer`、`amp`、`project` 和 `name`。

训练默认启用 `prefetch=True`。首批同步准备，之后在 GPU 计算当前批次时，CPU 提前准备下一批。最多预取一批，可用 `prefetch=False` 关闭。

### 训练性能分析

训练默认开启并行加载、标签缓存、HSV 查表、字节输入、异步上传、批量 GEMM、并行 TAL 和 BN、Split-K 及多图合并、权重缓存、直接写梯度、3×3 卷积优化和工作区复用。`workers` 和 `loader_workers` 默认均为 8，训练批量仍为 16。

`amp_backward`、`hip_graph`、`miopen_conv` 和性能诊断默认关闭，`split_k_budget=0`。可用命令行或 `cfg` 覆盖，配置写入 `args.yaml` 或 `resume.yaml`。独立 `val` 保留原默认值。关闭 `uint8_input` 会关闭 `async_upload`，关闭 `conv3x3` 会关闭 `spatial3x3`。下表列出各参数的用法。

| 参数 | 作用 |
|---|---|
| `loader_workers=8` | 常驻线程池并行读取、解码和增强同一训练批次内的图片。设为 0 关闭，线程数不超过 batch 和训练集大小。`workers` 仍控制 OpenCV 内部线程。 |
| `cache_labels=True` | 训练时首次读取后在内存中保留解析后的检测、分割、姿态和旋转框原始文本标注。缺失文件按空标注缓存，训练中更换标签需重启进程。 |
| `profile=True` | 按轮写入 `profile.csv`，统计训练吞吐、数据准备、预取等待、图片上传、前向、损失、TAL、反向、优化器与 EMA、验证和保存耗时。 |
| `check_data=True` | 按批写入 `batches.csv`，记录增强后的像素和标签指纹。同一构建下核对数据顺序及增强结果。计算指纹有额外开销，正式测速时关闭。 |
| `batched_gemm=True` | 普通卷积使用 rocBLAS 批量矩阵乘法，反向分块累加权重梯度，各层默认共用 144 MiB 工作区。单图保留原路径。浮点累加顺序可能产生微小差异。 |
| `parallel_tal=True` | Detect 按目标并行筛选候选点并解决匹配冲突，支持 Top-1 和 Top-10。其他任务沿用原匹配逻辑。 |
| `parallel_bn=True` | 对每通道至少 8192 个元素、通道数不超过 256 的训练层，分块计算 BatchNorm 的统计量和反向梯度。验证和冻结层保留原路径。 |
| `split_k=True` | 对空间维度较大、权重较少的普通卷积，将权重梯度的空间求和拆成等长片段，复用批量 GEMM 工作区并按固定顺序累加。 |
| `amp_backward=True` | 在 FP16/BF16 训练中复用低精度卷积输入和权重，反向矩阵乘法使用低精度操作数、FP32 累加。可节省显存，实际速度取决于 GPU 和矩阵形状。FP32 训练不受影响。 |
| `hsv_lut=True` | 为每张训练图建立三通道查找表，保留原 HSV 抽样、舍入及饱和规则。 |
| `uint8_input=True` | 上传 HWC 字节图像和每张图的通道顺序标记，GPU 一次完成通道选择、归一化及 NCHW 排列。 |
| `cache_weights=True` | 跨梯度累积批次复用 FP16/BF16 卷积权重。参数更新、EMA 交换、检查点恢复时失效。 |
| `async_upload=True` | 训练使用两个页锁定主机缓冲和两个独立显存缓冲，启用字节输入。额外缓冲大小每端约为 `2 × batch × 3 × imgsz²` 字节。 |
| `direct_grad=True` | 对仅由 BatchNorm 消费的卷积中间张量，直接写入梯度，跳过清零。分支梯度仍然累加。 |
| `conv3x3=True` | 对步长为 1 或 2 的普通 3×3 卷积合并展开与精度转换，并使用专用反向收集内核。 |
| `reuse_workspace=True` | FP32 反向训练时，各层的低精度前向输入共用卷积工作区。工作区由 64 MiB 增至 144 MiB，反向可以处理更大的分块。混合精度反向和超出容量的输入仍单独分配。 |
| `spatial3x3=True` | 步长为 1 的普通 3×3 卷积按输入像素展开，每个像素只做一次精度转换。反向按同一位置收集九个偏移的梯度。 |
| `grouped_split_k=True` | 将同一分块内多张图片的 Split-K 权重梯度合并为一次 rocBLAS 调用。关闭 `split_k` 或 `batched_gemm` 会关闭合并。硬件或接口不支持时退回逐图计算。 |
| `split_k_budget=64` | 在 Split-K 开启时，按工作区能容纳的图片数限制分片总数。每张图至少保留一份，默认 0 不限制。调整分片数可能改变浮点累加误差。 |
| `hip_graph=True` | 用 HIP Graph 重放梯度范数计算。动态损失缩放或累积次数导致系数变化时重建。 |
| `miopen_conv=True` | 对 3×3 普通卷积按形状缓存 MIOpen 方案。FP32 训练使用原生前反向，AMP 保留原前向，仅替换 FP32 反向。开启 AMP 反向时优先使用原混合精度路径。无法创建方案时回退并记录日志。 |
| `profile_layers=100` | 从每轮第一批开始每 100 批记录卷积、深度卷积、BN 的前反向耗时到 `layers.csv`。0 表示关闭。采样批次末尾有一次额外同步。 |

`profile.csv` 的耗时单位为毫秒。预取准备与 GPU 计算可重叠，`prefetch_wait_ms` 只计主线程等待预取的时间。`tal_ms` 已包含在 `loss_total_ms` 中，标签上传也计入损失阶段。`train_ms` 不含验证和保存。各阶段耗时不能直接相加。

```powershell
# 检查各组输入，首个不一致的批次会报告文件和行号
.\tools\train-speed.ps1 -Compare all -CheckData
# 以开启预取的原实现为基线，对比同时开启两项优化，跳过首轮并报告吞吐中位数
.\tools\train-speed.ps1 -Compare both -Model weights\yolov8n.pt -Batch 8 -Amp fp16 -Images 256 -Repeat 3 -ProfileStages
# 从预取 + 批量 GEMM 开始，依次增加并行加载、标签缓存和并行 TAL
.\tools\train-speed.ps1 -Compare pipeline -LoaderWorkers 4 -Batch 4 -Images 128 -Repeat 2
# 以上一组全开为基线，依次开启 parallel_bn、split_k 和 amp_backward
.\tools\train-speed.ps1 -Compare split -Images 128 -Batch 4 -Repeat 2
# 每种配置跑完同一份 5000 张图的训练清单。先比较 batch，再在最快的 batch 上比较加载线程
.\tools\train-speed.ps1 -Compare tune -Images 5000 -Epochs 1 -SkipEpochs 0 -LoaderWorkers 8
# 固定 batch 和线程数，比较输入优化、卷积内核和梯度范数图重放
.\tools\train-speed.ps1 -Compare stages -Images 5000 -Batch 8 -LoaderWorkers 8 -Epochs 1 -SkipEpochs 0
# 以 stages 的 kernels 组为起点，依次加入工作区复用和按像素展开
.\tools\train-speed.ps1 -Compare hotspots -Images 5000 -Batch 8 -LoaderWorkers 8 -Epochs 1 -SkipEpochs 0
# 在 spatial 组基础上对比多图合并，再限制分片数。GroupedFallbacks 记录是否发生回退
.\tools\train-speed.ps1 -Compare weightgrad -SplitKBudget 64 -Images 5000 -Batch 8 -LoaderWorkers 8 -Epochs 1 -SkipEpochs 0
```

`-Compare` 还支持 `prefetch`（默认）、`gemm`、`tal`、`both`、`all`（原五组对照）、`loader`、`gpu`、`graph` 和 `native`。调优时可传 `-BatchSizes 4,8,16,24,32,48,64 -ThreadCounts 4,6,8`。原始记录在 `tuning.csv`，无溢出的候选按吞吐中位数写入 `ranking.csv`。不同 batch 会影响归一化统计、梯度累积和更新次数。调优结果只用于速度选择。

固定配置对照写入 `summary.csv`。可用 `-LayerInterval 100 -ProfileStages` 单独定位热点，或用 `-CheckData` 核对 GPU 实际归一化输入和标注。测速时关闭这些诊断。检查 `Steps`、`Overflows`、`NativeFallbacks` 和训练损失。输入指纹一致不能保证浮点运算结果或最终精度一致。

## 全量验证

每组最多 5 轮，指标达到初始权重基线减 3 个百分点时早停。以下为 ROCm 10.2.0 的 12 组 Nano 回归结果（2026-12-31 完成，W7900D），与 7.2.1 基线的逐组对比见 [verify-n-results-10.2.0.md](reports/verify-n-results-10.2.0.md)。「差距」列每格约 1 个百分点，█ 低于基线、░ 高于基线。

<!-- results:start -->

| 模型 | 任务 | 数据集 | 轮次 | 最新精度 | 基线 | 差值（pp） | 差距 | 状态 |
| --- | --- | --- | ---: | ---: | ---: | ---: | :--- | --- |
| yolov8n | 目标检测 | COCO2017 | 1 | 34.52% | 36.30% | -1.78 | ██ | 达标早停 |
| yolo11n | 目标检测 | COCO2017 | 1 | 36.13% | 38.33% | -2.20 | ██ | 达标早停 |
| yolo26n | 目标检测 | COCO2017 | 1 | 37.92% | 38.92% | -1.01 | █ | 达标早停 |
| yolov8n-seg | 实例分割 | COCO2017 | 1 | 27.72% | 28.18% | -0.46 | █ | 达标早停 |
| yolo11n-seg | 实例分割 | COCO2017 | 1 | 29.21% | 29.88% | -0.67 | █ | 达标早停 |
| yolo26n-seg | 实例分割 | COCO2017 | 1 | 31.31% | 30.40% | +0.90 | ░ | 达标早停 |
| yolov8n-pose | 姿态估计 | COCO Keypoints | 1 | 48.60% | 50.51% | -1.91 | ██ | 达标早停 |
| yolo11n-pose | 姿态估计 | COCO Keypoints | 1 | 47.88% | 50.24% | -2.35 | ██ | 达标早停 |
| yolo26n-pose | 姿态估计 | COCO Keypoints | 1 | 58.09% | 56.76% | +1.32 | ░ | 达标早停 |
| yolov8n-obb | 旋转框检测 | DOTA v1.0 | 2 | 30.44% | 33.40% | -2.96 | ███ | 达标早停 |
| yolo11n-obb | 旋转框检测 | DOTA v1.0 | 2 | 31.16% | 33.96% | -2.80 | ███ | 达标早停 |
| yolo26n-obb | 旋转框检测 | DOTA v1.0 | 5 | 29.66% | 33.77% | -4.11 | ████ | 完成，未达阈值 |

<!-- results:end -->

## 构建

两端共用 C++20、CMake 3.20+、Ninja、HIP、rocBLAS、MIOpen、OpenCV（core、imgproc、imgcodecs、geometry）、yaml-cpp、libzip 和 libcurl。程序通过 libcurl 下载官方权重。默认 GPU 架构为 `gfx1100`，可在配置时用 `-DGPU_ARCH=...` 覆盖。

### 依赖版本

Windows 和 Linux 共用 [dependencies.lock.json](dependencies.lock.json)，以 Windows 开发包版本为准。CMake 核对 ROCm SDK 和七个组件的头文件或版本元数据，缺失或不匹配时停止配置。升级时只在锁文件中调整版本，然后同步两端的开发包。切换 SDK 或依赖目录后请使用干净的构建目录。

可以单独检查版本，无需编译。将下面的路径替换为实际的 SDK 和 C++ 库前缀。

```sh
cmake "-DROCM_ROOT=/path/to/rocm" "-DYOLO_CPP_ROOT=/path/to/cpp" -P cmake/DependencyVersions.cmake
```

### 当前版本状态（Windows 已验证）

当前锁定 rocm 10.2.0 / hip 7.17.26434 / rocblas 5.8.0 / miopen 3.6.2（OpenCV 5.1.0、yaml-cpp 0.8.0、libzip 1.12.1、libcurl 8.24.0 不变）。Windows SDK 位于 `YoloROCmPulse-deps/windows-x64/rocm-sdk-10.2.0`，来自 TheRock 包 `therock-dist-windows-gfx110X-all-10.2.0.tar.gz`（SHA-256 `C83ED503…58E1`）。在 AMD Radeon PRO W7900D（gfx1100）、驱动 32.0.31036.5004（HIP 运行时 10.0.3686）上验证通过：gradients 8/8、三精度训练损失与 7.2.1 基线完全一致、val/resume 成功、显存 -24 MiB、CTest 通过。全量 12 组 Nano 回归已完成：11 组达到基线减 3 个百分点后早停，yolo26n-obb 跑满 5 轮未达阈值（-4.11pp，与 7.2.1 一致）；与 7.2.1 基线逐组对比最大差值变化 0.37pp（yolov8n-pose），其余 ≤0.16pp，回归通过，详见 [verify-n-results-10.2.0.md](reports/verify-n-results-10.2.0.md)。Linux 缺少匹配 SDK 未验证，仅记录 Windows 状态。验收细节见 `runs/rocm-10.2.0/ACCEPTANCE-10.2.0.md`。

已知事项：

- System32 驱动自带旧版 `amdhip64_7.dll`（10.0.3679）会遮蔽 SDK 版（10.0.3686），导致 rocBLAS `hipErrorInvalidDeviceFunction:98`。绕过方式是把 SDK 的 `amdhip64_7.dll` 复制到可执行目录（应用目录优先）；默认 `cmake --install` 不会自动处理，需按 Windows x64 一节在 `bin` 下执行同样的复制。`tools/verify-n-train-win.ps1` 运行队列时会在启动前校验：与所选 SDK 不一致时尝试替换，替换或最终校验失败才停止。
- 每进程固定 +10s GPU 初始化开销。
- hipBLASLt 1.5.0 改为按架构子目录组织，环境脚本会显式清除 `HIPBLASLT_TENSILE_LIBPATH`（包括旧会话继承的值），由库相对自身位置探测并追加架构子目录。

回退：旧 SDK `windows-x64/rocm-sdk` 与旧构建 `build-windows` 保留；回退需还原 `dependencies.lock.json` 与 `cmake/Windows.cmake`，再从旧构建重新安装。注意 `bin` 下若残留 10.2.0 的应用目录 `amdhip64_7.dll`，仅重装旧版 `yolo.exe` 不会更新它：需换回匹配的旧 SDK（7.2.1）`amdhip64_7.dll`，或改用单独的干净旧目录运行。

### Linux

安装锁文件指定的 ROCm SDK（含 hipcc、rocBLAS 和 MIOpen）。优先使用 `/opt/rocm-<版本>`，其次查找 `rocm-sdk path --root` 和 `/opt/rocm`。可用 `-DROCM_ROOT=...` 覆盖。通用 C++ 库依次从 `../YoloROCmPulse-deps/linux-x64/cpp`、当前 Conda 环境或 `/usr` 选用一个前缀。可用 `-DYOLO_CPP_ROOT=...` 指定。

如需新建 Conda 环境，可从锁文件生成两端共用的版本清单。Windows 使用相同命令生成清单，环境前缀改为 `../YoloROCmPulse-deps/windows-x64/cpp`，C++ 库在该环境的 `Library` 目录。

```bash
cmake "-DYOLO_CONDA_SPEC=build-linux/conda-spec.txt" -P cmake/DependencyVersions.cmake
conda create --override-channels -c conda-forge -p ../YoloROCmPulse-deps/linux-x64/cpp --file build-linux/conda-spec.txt
```

```bash
cmake --preset linux
cmake --build --preset linux
ctest --preset linux
cmake --install build-linux
./bin/yolo checks
```

### Windows x64

使用 VS 2022 的 x64 开发者 PowerShell、C++ 桌面开发工具、Windows SDK 和 Ninja。需要带有 MIOpen 的 AMD Clang 工具链及匹配的 ROCm 运行库。仅安装常规 HIP SDK 可能缺少 MIOpen。

默认从项目同级的 `YoloROCmPulse-deps/windows-x64` 读取 `rocm-sdk-<版本>`（当前为 `rocm-sdk-10.2.0`）和 `cpp/Library`。其他位置可用 `-DYOLO_WINDOWS_DEPS=...` 配置，或分别指定 `-DROCM_ROOT=...` 和 `-DYOLO_CPP_ROOT=...`。更换 SDK 时使用新的构建目录或清除原 CMake 缓存。

```powershell
cmake --preset windows
. .\build-windows\WindowsEnvironment.ps1
cmake --build --preset windows
ctest --preset windows
cmake --install build-windows
Copy-Item "$env:HIP_PATH\bin\amdhip64_7.dll" .\bin\ -Force
.\bin\yolo.exe checks
```

上面 `Copy-Item` 是驱动旧版 `amdhip64_7.dll` 遮蔽问题的必要绕过（见「已知事项」），干净克隆在驱动 32.0.31036.5004 上需照做；源路径使用已加载环境脚本设置的 `$env:HIP_PATH`，自定义 `-DROCM_ROOT` 时同样适用。

新终端运行前重新加载生成的 `WindowsEnvironment.ps1`，它只为当前进程设置 DLL 和 GPU 库搜索路径。两套预设都将程序安装到项目的 `bin` 目录。CTest 检查平台接口和路径映射，GPU 梯度测试需单独构建并运行 `gradients` 目标。

### 模块边界

- `src/platform/Platform.hpp` 定义系统接口。CMake 只编译当前系统的实现，系统专用的工具链和依赖规则位于 `cmake/Linux.cmake` 与 `cmake/Windows.cmake`。
- `src/common` 负责参数和 UTF-8 路径，`src/io` 负责文件、权重与下载，`src/data`、`src/model`、`src/train` 共用同一套训练逻辑。
- `src/core` 包含张量和计算图。GPU 后端由 `cmake/backends` 选择，当前仅实现 ROCm，位于 `src/core/backends/rocm`。

## 范围与来源

单卡 GPU 训练。输出 `best.safetensors` 和 `last.ckpt`。实现与 Ultralytics 的损失、增强和指标计算存在差异。模型与数据配置来自 [Ultralytics](https://github.com/ultralytics/ultralytics)，权重来自 [Ultralytics Assets](https://github.com/ultralytics/assets)。许可证见 [LICENSE](LICENSE)。
