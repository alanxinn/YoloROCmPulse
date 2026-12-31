# YoloROCmPulse 升级至 ROCm 10.2.0 的计划

以提交 `2532608` 为基线，先用提供的 TheRock 包验证 Windows x64、`gfx1100`，再同步 Linux。保留两端共用的精确版本锁。本文仅记录静态核对结果和后续操作，尚未切换 SDK、编译或执行 GPU 测试。（历史方案，见执行记录：实际实施与验收见 TASK_STATUS.md 执行记录，当前做法以实施记录为准。）

## 1. 已核对的版本

本地归档为项目同级的 `..\YoloROCmPulse-deps\therock-dist-windows-gfx110X-all-10.2.0.tar.gz`。本机计算的 SHA-256 为 `C83ED503B77AB8AA72116D5C9236CDEC387D2C7EBF4DBDE8BCD90676F7E458E1`，供后续比对文件是否一致。

| [锁文件](dependencies.lock.json)字段 | 当前版本 | 目标版本 | 包内依据 |
| --- | --- | --- | --- |
| `rocm` | 7.2.1 | **10.2.0** | `.info/version` |
| `hip` | 7.2.53211 | **7.17.26434** | `include/hip/hip_version.h` |
| `rocblas` | 5.2.0 | **5.8.0** | `include/rocblas/internal/rocblas-version.h` |
| `miopen` | 3.5.1 | **3.6.2** | `include/miopen/version.h` |

保留 OpenCV 5.1.0、yaml-cpp 0.8.0、libzip 1.12.1 和 libcurl 8.24.0。新包的版本文件与 [现有 CMake 校验逻辑](cmake/DependencyVersions.cmake) 一致，继续逐项精确匹配。

## 2. Windows 迁移顺序

### 第一步　并行安装，保留旧环境

先在项目根目录加载 `build-windows/WindowsEnvironment.ps1`，运行旧版 `gradients.exe`，按第 3 节记录 7.2.1 的梯度误差、训练损失、耗时和显存。基线测试设 `$build = 'build-windows'`，将示例的 `$out` 改为 `'runs/rocm-7.2.1'`。完成后在项目根目录新开 VS 2022 x64 开发者 PowerShell，执行以下操作。

```powershell
$deps = (Resolve-Path ..\YoloROCmPulse-deps).Path
$archive = Join-Path $deps 'therock-dist-windows-gfx110X-all-10.2.0.tar.gz'
$sdk = Join-Path $deps 'windows-x64\rocm-sdk-10.2.0'
$cpp = Join-Path $deps 'windows-x64\cpp\Library'
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne 'C83ED503B77AB8AA72116D5C9236CDEC387D2C7EBF4DBDE8BCD90676F7E458E1') {
    throw '压缩包与计划核对的文件不一致'
}
if (Test-Path $sdk) { throw '目标已存在，请先核对，避免混装' }
New-Item -ItemType Directory -Path $sdk -ErrorAction Stop | Out-Null
tar.exe -xzf $archive -C $sdk
if ($LASTEXITCODE -ne 0) { throw 'SDK 解包失败' }
Get-Content "$sdk\.info\version"
```

归档根目录直接包含 `.info`、`.kpack`、`bin`、`include` 和 `lib`。完整保留目录层级，确认版本为 `10.2.0`。原 `windows-x64/rocm-sdk` 和 `build-windows` 留作回退。

### 第二步　更新版本锁和默认路径

- [ ] 在 `dependencies.lock.json` 同时更新上表四项。修改 [cmake/Windows.cmake](cmake/Windows.cmake)，将默认 `ROCM_ROOT` 设为 `${YOLO_WINDOWS_DEPS}/rocm-sdk-${YOLO_ROCM_VERSION}`，继续允许显式覆盖。保留原 `YOLO_CPP_ROOT`。
- [ ] 保留 [ROCm 后端配置](cmake/backends/ROCm.cmake) 的编译和链接参数。已确认包内存在 `lib/llvm/bin/clang++.exe`、`lld-link.exe`、`lib/llvm/amdgcn/bitcode/ocml.bc` 及 `lib` 下的 `amdhip64.lib`、`rocblas.lib`、`MIOpen.lib`。先验证现有参数，再依据具体错误调整。
- [ ] 核对 [WindowsEnvironment.ps1.in](cmake/WindowsEnvironment.ps1.in)。新旧包都有 `amdhip64_7.dll`，检查进程实际加载的 HIP、rocBLAS、MIOpen DLL 路径均来自新 SDK。保留 `bin/rocm_kpack.dll` 及 `.kpack` 内的 `gfx1100` 资源。
- [ ] rocBLAS 资源仍在 `bin/rocblas/library`。hipBLASLt 文件由旧版平铺改为 `bin/hipblaslt/library/gfx1100/` 等子目录。先测试现有环境变量。若报 Tensile 文件缺失，在新进程中取消 `HIPBLASLT_TENSILE_LIBPATH` 后复测，按实际查找路径修订模板，避免硬编码单一显卡型号。

### 第三步　独立构建和后端适配

以下命令供实施升级时逐条执行，任何一步返回非零即停止。使用独立目录，避免预设复用旧编译器缓存。

```powershell
$build = 'build-windows-rocm-10.2.0'
cmake "-DROCM_ROOT=$sdk" "-DYOLO_CPP_ROOT=$cpp" -P cmake/DependencyVersions.cmake
cmake --preset windows -B $build -DGPU_ARCH=gfx1100
. ".\$build\WindowsEnvironment.ps1"
& "$sdk\bin\hipInfo.exe"
cmake --build $build --target yolo gradients platform_tests
ctest --test-dir $build --output-on-failure
& ".\$build\yolo.exe" checks
& ".\$build\gradients.exe"
```

检查 `CMakeCache.txt` 的 SDK、Clang 和三个导入库路径，确认默认配置选中新目录。另用原 SDK 执行版本检查，预期明确拒绝 7.2.1。

已在新头文件中找到 `rocblas_sgemm`、`rocblas_gemm_ex`、`miopenPoolingGetWorkSpaceSizeV2` 和池化前后向接口。若出现编译或数值回归，优先核查 [backend.hpp](src/core/backends/rocm/backend.hpp) 中的 HIP 内核、半精度类型、GEMM 累加类型与池化工作区大小。保持训练算法、权重格式和测试阈值不变。

## 3. 验收标准

1. **设备与算子**　`platform_paths` 通过，`hipInfo` 和 `yolo checks` 识别目标设备，HIP、rocBLAS、MIOpen 初始化成功。CTest 只覆盖平台测试，须单独运行 [gradients](tests/gradients.cpp)，8 组误差均须小于 `0.015`。
2. **训练与恢复**　用本机已有的 `weights/yolo11n.pt` 和 `datasets/windows-smoke/data.yaml`，保持同一设备、种子和批量，分别验证 FP32、FP16、BF16。以下示例使用首次运行的输出目录，复跑时更换目录。

```powershell
$yolo = ".\$build\yolo.exe"
$out = 'runs/rocm-10.2.0'
$data = 'datasets/windows-smoke/data.yaml'
foreach ($amp in 'fp32','fp16','bf16') {
    & $yolo detect train model=weights/yolo11n.pt data=$data epochs=1 batch=2 imgsz=256 seed=0 amp=$amp project=$out name=$amp
    if ($LASTEXITCODE -ne 0) { throw "$amp 训练失败" }
}
& $yolo detect val model=$out/fp16/weights/best.safetensors data=$data batch=2 imgsz=256 amp=fp16
& $yolo detect train model=$out/fp16/weights/last.ckpt resume=True epochs=2 batch=2 imgsz=256 amp=fp16
```

3. **结果对比**　三种精度均完成训练和验证，损失有限，权重可重载，续训到第 2 轮且优化器步数增加。对照 7.2.1 记录，区分首次内核加载与稳定运行耗时。若损失、耗时或显存出现明显变化，用相同输入复跑并记录原因。小样本仅用于功能验证。
4. **全量回归**　在运行 [Windows 验证队列](tools/verify-n-train-win.ps1) 前，让脚本从同一构建目录加载环境和程序。当前脚本固定加载 `build-windows` 的环境并优先选用 `bin/yolo.exe`。同步调整启动和报告脚本，将新结果、断点及完成标记与 `runs/verify5` 隔离。按 [原 12 组 Nano 记录](reports/verify-n-results.md) 对比检测、分割、姿态和旋转框。`yolo26n-obb` 在旧版中也未达标，需对比实际指标差值。

## 4. Linux 同步、发布与回退

- [ ] **Linux**　现有离线目录为 `rocm-7.2.1-ubuntu24.04`。另行准备匹配上表的 Linux SDK 和 hipcc，安装到 `/opt/rocm-10.2.0` 或显式指定 `ROCM_ROOT`。沿用 [cmake/Linux.cmake](cmake/Linux.cmake)，在干净目录完成版本检查、Linux 预设构建、CTest、梯度及训练验证。共用锁更新后旧 Linux SDK 将无法配置，Linux 未通过前仅记录 Windows 验证状态。
- [ ] **发布**　同步 [中文说明](README.md)、[英文说明](README.en.md) 和外部依赖目录说明，记录 SDK 目录、驱动、设备架构、版本组合和测试结果。用干净的默认构建目录重新生成环境脚本，验收后再安装到项目 `bin` 并复测 `yolo checks`。
- [ ] **回退**　若无法加载运行库、梯度超限或训练恢复失败，撤回本次锁文件、默认路径及相关适配改动。新开终端加载保留的 7.2.1 环境，使用对应旧程序复测。若已更新 `bin`，从旧构建重新安装。保留两次日志和输出供排查。
