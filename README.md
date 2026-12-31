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

`prefetch=True` 用后台线程提前在 CPU 上准备下一批的图像读取与增强，与当前批的 GPU 前反向重叠，以降低训练耗时。首批始终同步构建，之后任一时刻至多有一批在后台准备；单批数据集不启用后台预取。额外主机内存约为一个在制批次的像素与标签数据（像素为 `batch×3×imgsz×imgsz×4` 字节）。默认关闭，保持原串行路径；开启后不改变训练参数、精度设置和增强 RNG 抽样序列。对照方法：相同参数分别开关 `prefetch`，比较 `results.csv` 的 `seconds` 列或日志中的 `images/s`。该开关的提速幅度未在本仓库实测。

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
