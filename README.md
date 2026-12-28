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

## 全量验证

每组最多 5 轮，指标达到初始权重基线减 3 个百分点时早停。以下为验证集结果，随训练更新。

<!-- results:start -->

| 模型 | 任务 | 数据集 | 已完成轮次 | 最新精度 | 初始基线 | 差值（百分点） | 状态 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| yolov8n | 目标检测 | COCO2017 | 1 | 34.28% | 36.30% | -2.02 | 手动跳过 |
| yolo11n | 目标检测 | COCO2017 | 1 | 35.97% | 38.33% | -2.35 | 达标早停 |
| yolo26n | 目标检测 | COCO2017 | 1 | 38.00% | 38.92% | -0.92 | 达标早停 |
| yolov8n-seg | 实例分割 | COCO2017 | 1 | 27.80% | 28.18% | -0.38 | 本轮后停止 |
| yolo11n-seg | 实例分割 | COCO2017 | 1 | 29.22% | 29.88% | -0.66 | 达标早停 |
| yolo26n-seg | 实例分割 | COCO2017 | 1 | 31.31% | 30.40% | +0.90 | 达标早停 |
| yolov8n-pose | 姿态估计 | COCO Keypoints | 1 | 61.31% | 63.07% | -1.76 | 达标早停 |
| yolo11n-pose | 姿态估计 | COCO Keypoints | 1 | 61.08% | 63.28% | -2.20 | 达标早停 |
| yolo26n-pose | 姿态估计 | COCO Keypoints | 1 | 68.81% | 67.91% | +0.90 | 达标早停 |
| yolov8n-obb | 旋转框检测 | DOTA v1.0 | 1 | 30.65% | 33.40% | -2.76 | 达标早停 |
| yolo11n-obb | 旋转框检测 | DOTA v1.0 | 1 | 31.47% | 33.96% | -2.49 | 达标早停 |
| yolo26n-obb | 旋转框检测 | DOTA v1.0 | 5 | 29.38% | 33.77% | -4.39 | 完成，未达阈值 |

<!-- results:end -->

## 构建

两端共用 C++20、CMake 3.20+、Ninja、HIP、rocBLAS、MIOpen、OpenCV（core、imgproc、imgcodecs、geometry）、yaml-cpp、libzip 和 libcurl。程序通过 libcurl 下载官方权重。默认 GPU 架构为 `gfx1100`，可在配置时用 `-DGPU_ARCH=...` 覆盖。

### 依赖版本

Windows 和 Linux 共用 [dependencies.lock.json](dependencies.lock.json)，以 Windows 开发包版本为准。CMake 核对 ROCm SDK 和七个组件的头文件或版本元数据，缺失或不匹配时停止配置。升级时只在锁文件中调整版本，然后同步两端的开发包。切换 SDK 或依赖目录后请使用干净的构建目录。

可以单独检查版本，无需编译。将下面的路径替换为实际的 SDK 和 C++ 库前缀。

```sh
cmake "-DROCM_ROOT=/path/to/rocm" "-DYOLO_CPP_ROOT=/path/to/cpp" -P cmake/DependencyVersions.cmake
```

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

默认从项目同级的 `YoloROCmPulse-deps/windows-x64` 读取 `rocm-sdk` 和 `cpp/Library`。其他位置可用 `-DYOLO_WINDOWS_DEPS=...` 配置，或分别指定 `-DROCM_ROOT=...` 和 `-DYOLO_CPP_ROOT=...`。更换 SDK 时使用新的构建目录或清除原 CMake 缓存。

```powershell
cmake --preset windows
. .\build-windows\WindowsEnvironment.ps1
cmake --build --preset windows
ctest --preset windows
cmake --install build-windows
.\bin\yolo.exe checks
```

新终端运行前重新加载生成的 `WindowsEnvironment.ps1`，它只为当前进程设置 DLL 和 GPU 库搜索路径。两套预设都将程序安装到项目的 `bin` 目录。CTest 检查平台接口和路径映射，GPU 梯度测试需单独构建并运行 `gradients` 目标。

### 模块边界

- `src/platform/Platform.hpp` 定义系统接口。CMake 只编译当前系统的实现，系统专用的工具链和依赖规则位于 `cmake/Linux.cmake` 与 `cmake/Windows.cmake`。
- `src/common` 负责参数和 UTF-8 路径，`src/io` 负责文件、权重与下载，`src/data`、`src/model`、`src/train` 共用同一套训练逻辑。
- `src/core` 包含张量和计算图。GPU 后端由 `cmake/backends` 选择，当前仅实现 ROCm，位于 `src/core/backends/rocm`。

## 范围与来源

单卡 GPU 训练。输出 `best.safetensors` 和 `last.ckpt`。实现与 Ultralytics 的损失、增强和指标计算存在差异。模型与数据配置来自 [Ultralytics](https://github.com/ultralytics/ultralytics)，权重来自 [Ultralytics Assets](https://github.com/ultralytics/assets)。许可证见 [LICENSE](LICENSE)。
