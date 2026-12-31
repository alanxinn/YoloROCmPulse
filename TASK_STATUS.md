# ROCm 10.2.0 升级实施进度

依据：`ROCm-10.2-upgrade-plan.md`。每个任务由独立子智能体顺序执行。

## 任务清单

| # | 任务 | 状态 |
| --- | --- | --- |
| 1 | 记录 7.2.1 基线（gradients 误差、fp32/fp16/bf16 训练损失/耗时/显存、val、resume），输出 `runs/rocm-7.2.1` | ✅ 完成 |
| 2 | 校验 10.2.0 归档 SHA-256 并解压到 `windows-x64/rocm-sdk-10.2.0`，确认 `.info/version` | ✅ 完成 |
| 3 | 更新 `dependencies.lock.json` 四项版本；`cmake/Windows.cmake` 默认 `ROCM_ROOT` 改为 `rocm-sdk-${YOLO_ROCM_VERSION}` | ✅ 完成 |
| 4 | 对照新包核对 `cmake/backends/ROCm.cmake` 编译链接参数与 `cmake/WindowsEnvironment.ps1.in`（hipBLASLt 子目录等），必要时修订模板 | ✅ 完成 |
| 5 | 独立构建 `build-windows-rocm-10.2.0`：版本检查、preset 配置、hipInfo、构建三目标、ctest、`yolo checks`、gradients；核对 CMakeCache；旧 SDK 版本检查应拒绝 | ✅ 完成 |
| 6 | 验收测试：三精度训练/val/resume，与 7.2.1 基线对比损失、耗时、显存 | ✅ 完成（发现 DLL 遮蔽问题，已绕过） |
| 7 | 全量回归：调整 `tools/verify-n-train-win.ps1` 等脚本从新构建目录加载，输出与 `runs/verify5` 隔离，运行并与 `reports/verify-n-results.md` 对比 | ✅ 完成（12 组全部完成：11 组达标早停，yolo26n-obb 跑满 5 轮未达阈值 -4.11pp、与 7.2.1 一致；回归通过，详见执行记录任务 7） |
| 8 | 发布：更新 README.md / README.en.md / 依赖说明，干净默认目录重生成环境脚本，安装到 `bin` 并复测 `yolo checks` | ✅ 完成 |

## 挂起事项

- 历史方案说明：`ROCm-10.2-upgrade-plan.md` 为执行前计划（历史方案，见执行记录），DLL 遮蔽的正式修复以任务 7 返工记录为准，当前做法见实施记录。
- Linux 同步（计划第 4 节）：缺少匹配的 Linux 10.2.0 SDK，仅记录 Windows 验证状态。
- 回退（计划第 4 节）：仅在加载失败、梯度超限或训练恢复失败时触发。

## 关键信息

- 归档：项目同级 `..\YoloROCmPulse-deps\therock-dist-windows-gfx110X-all-10.2.0.tar.gz`
- SHA-256：`C83ED503B77AB8AA72116D5C9236CDEC387D2C7EBF4DBDE8BCD90676F7E458E1`
- 目标版本：rocm 10.2.0 / hip 7.17.26434 / rocblas 5.8.0 / miopen 3.6.2
- GPU：AMD Radeon PRO W7900D（gfx1100），驱动 32.0.31036.5004
- 旧环境保留：`windows-x64/rocm-sdk`、`build-windows`

## 执行记录

- 任务 1（基线）：8/8 梯度通过（最大 deconv 2.50e-4），fp32/fp16/bf16 训练均成功（train_loss 4.119/4.121/4.149），val 与训练验证值一致，resume 至 epoch 2 步数 1→2 成功。显存自报 fp32=543、fp16/bf16=607 MiB（系统计数器不可用）。详见 `runs/rocm-7.2.1/BASELINE-7.2.1.md`。
- 任务 2（SDK 解压）：哈希一致，解压成功，`.info/version`=10.2.0。clang++/lld-link（同在 lib\llvm\bin）、ocml.bc、三个导入库、三个版本头、rocm_kpack.dll、rocblas\library、hipInfo、amdhip64_7.dll、.kpack gfx1100 资源全部就位。hip 7.17.26434 / rocblas 5.8.0 / miopen 3.6.2 与计划一致。注意：hipblaslt 由平铺改为 `bin/hipblaslt/library/gfx1100/` 等按架构子目录（.co/.dat.zlib/.hsaco），任务 4 需核对环境模板。
- 任务 3（版本锁与默认路径）：`dependencies.lock.json` 更新为 rocm 10.2.0 / hip 7.17.26434 / rocblas 5.8.0 / miopen 3.6.2；`cmake/Windows.cmake` 第 4 行默认 ROCM_ROOT 改为 `${YOLO_WINDOWS_DEPS}/rocm-sdk-${YOLO_ROCM_VERSION}`。新 SDK 版本检查通过（退出码 0），旧 SDK 明确拒绝 7.2.1。仅改这两个文件。
- 任务 4（后端配置核对）：ROCm.cmake 与新包全部兼容，未改动。backend.hpp 所用 rocblas_sgemm/gemm_ex、miopen 池化接口、__half 等在新头文件中均存在。hipBLASLt 1.5.0 改为按架构子目录（library/gfx1100/ 等）：源码证实设置 HIPBLASLT_TENSILE_LIBPATH 时原样使用、不做架构子目录追加，故从 WindowsEnvironment.ps1.in 移除该变量，由库相对 DLL 自动探测并追加架构目录（不硬编码显卡型号）。ROCBLAS_TENSILE_LIBPATH 保留（新包 rocblas/library 仍平铺）。
- 任务 5（独立构建）：无需任何代码修复。版本检查通过；VS 2022 DevShell（自带 Ninja）下配置成功，Clang 24.0.0；CMakeCache 的 ROCM_ROOT/编译器/三导入库均指向新 SDK，默认配置也选中 rocm-sdk-10.2.0；hipInfo 识别 W7900D gfx1100 47.98GB；yolo/gradients/platform_tests 构建成功；ctest platform_paths 通过；gradients 8/8 误差与基线一致（最大 deconv 2.503e-4）；yolo checks 通过；旧 SDK 明确拒绝 7.2.1。
- 任务 6（验收测试）：数值正确性通过——三精度 train_loss 与基线完全一致（4.11899/4.12091/4.14858），val 与训练验证值一致，resume epoch 2/2 步数 1→2 成功，显存 -24 MiB。两个问题：①阻塞性：进程实际加载 System32\amdhip64_7.dll（驱动 10.0.3679，低于 SDK 3686），rocBLAS 报 hipErrorInvalidDeviceFunction:98；已复制 SDK amdhip64_7.dll 到 build-windows-rocm-10.2.0\ 绕过（应用目录优先），待正式方案；②性能：每进程固定 +10s GPU 初始化开销（复跑确认非一次性缓存）。详见 runs/rocm-10.2.0/ACCEPTANCE-10.2.0.md。
- 任务 7（脚本改造，队列由用户手动运行）：①`verify-n-train-win.ps1` 新增 `-BuildDir/-OutDir` 参数（或环境变量 `YOLO_BUILD_DIR/YOLO_VERIFY_OUT`），默认新构建 `build-windows-rocm-10.2.0` 与隔离输出 `runs\verify5-rocm-10.2.0`；环境脚本/yolo.exe 跟随所选构建目录（当时实现为构建目录优先、bin 兜底，现已被返工取代，见下条）；Mutex 名随输出目录变化；启动时校验/自动复制 SDK amdhip64_7.dll 到可执行目录（DLL 遮蔽绕过）。②`verify-n-run-win.ps1` 同步传递构建/输出目录并更新提示。③`verify-n-report.py` 参数化 `--root/--out/--sync-readme`，默认读新队列、写独立报告 `reports/verify-n-results-10.2.0.md`，默认跳过 README 同步以保护旧记录。静态检查（PSParser 解析、py_compile）通过；DLL 预检确认 yolo.exe 加载应用目录 amdhip64_7.dll（10.0.3686.0）。曾短暂启动队列做预检，随即按用户要求终止（yolo PID 31688、队列 PID 29548）并清理 current/queue.pid/batch/queue.log 残留，无训练数据产生，runs\verify5-rocm-10.2.0 仅余 control\plan。旧 runs/verify5、reports/verify-n-results.md 未动。手动运行：`powershell -ExecutionPolicy Bypass -File tools\verify-n-run-win.ps1`；状态 `…verify-n-train-win.ps1 status`；报告 `py tools\verify-n-report.py`。队列完成后需与旧报告逐组对比（yolo26n-obb 重点核对 -4.11pp）。
 - 任务 7（队列运行完成，2026-12-31）：12 组全部完成——11 组达标早停，yolo26n-obb 跑满 5 轮未达阈值（-4.11pp，与 7.2.1 一致）。与 7.2.1 逐组对比：最大差值变化 0.37pp（yolov8n-pose -1.54→-1.91），其余 ≤0.16pp，回归通过。过程记录：首轮预检启动时 yolov8n 基线 val 被终止误判失败，队列静默跳过且清理误删了 queue.log（致日志首行即 yolo11n）；yolov8n 后单独补跑完成（epoch 1 达标早停，34.52% vs 基线 36.30%）。报告 `reports/verify-n-results-10.2.0.md` 由改造后的 `tools/verify-n-report.py` 生成（新增差距可视化列与 7.2.1 对比表），README.md / README.en.md / reports/README.md 已同步更新。
  - 任务 7 返工（发布前审查，当前做法，取代上文①中 bin 兜底与仅警告两处历史做法）：①运行模式只用所选构建目录配对的 WindowsEnvironment.ps1 与 yolo.exe，不再兜底 bin（避免新旧运行时混用），缺失时提示的构建命令指向所选目录；plan/status 不依赖环境脚本/yolo.exe/Python，可独立运行。②amdhip64_7.dll 按 SHA-256 与所选 SDK 源 DLL 比对：缺失复制、不一致先尝试替换，源/目标无法读取、替换失败或最终复核不一致即停止，成功消息仅在最终复核通过后输出。③Mutex 名改为规范化绝对输出路径的 SHA-256（相对/绝对/大小写/点段同目录同名），运行与 plan 模式均在持锁后写 plan（status 仅读不持锁），DLL 复制在锁内，finally 释放。④`verify-n-report.py`：.done 但基线/精度缺失或非法标「完成（数据缺失，未判定）」不判达标；对比表两代各读各的基线，仅两代指标名一致、基线为一致的有限数值且最新精度均有效的行计算差值变化（共享谓词），基线一致性按实际数据说明，行数按 plan 实际条目；--sync-readme 仅允许默认队列且在任何写入前拒绝无效组合；正式报告路径判定两边同以项目根规范化（支持任意 cwd、相对/绝对等价），非默认 --root 的默认输出不会覆盖两个正式报告。⑤WindowsEnvironment 模板显式清除 HIPBLASLT_TENSILE_LIBPATH（含旧会话继承值）；README 安装示例用 `$env:HIP_PATH` 作 DLL 复制源并补回退时 bin 残留 10.2.0 DLL 的处理。以上返工仅静态自查，未重跑队列/测试。
- 任务 8（发布）：①文档：README.md / README.en.md 新增「当前版本状态（Windows 已验证）」小节（SDK 目录与包 SHA-256、版本组合、设备/驱动、验证结果、DLL 遮蔽与 +10s 初始化已知事项、hipBLASLt 子目录变更、回退方式），Windows x64 章节默认路径更新为 `rocm-sdk-<版本>`；deps 两个 README 追加 10.2.0 条目，7.2.1 记录未动。②干净默认目录验证：`cmake --preset windows -B build-default-check`（VS 2022 DevShell，不传 -DROCM_ROOT）配置成功，CMakeCache 与生成的 WindowsEnvironment.ps1 均指向 rocm-sdk-10.2.0、无 HIPBLASLT_TENSILE_LIBPATH 赋值，验证后已删除。③安装：`cmake --install build-windows-rocm-10.2.0` 安装 `bin\yolo.exe`（configs 按现有逻辑跳过）；复制 SDK `amdhip64_7.dll`（10.0.3686.0）到 bin 绕过 System32 遮蔽，无其他 DLL 缺失。④复测：加载 WindowsEnvironment.ps1 后 `.\bin\yolo.exe checks` 输出 `ROCm 0 AMD Radeon PRO W7900D gfx1100 49136 MiB`，退出码 0。结果表格标记区、旧构建/旧 SDK/runs/verify5 未动。
