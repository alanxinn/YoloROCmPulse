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

训练默认开启并行加载、标签缓存、HSV 查表、字节输入、异步上传、批量 GEMM、并行 TAL 和 BN、Split-K 及多图合并、权重缓存、直接写梯度、3×3 卷积优化和工作区复用。通用配置使用 `workers=8`、`loader_workers=8` 和 `batch=16`。

在 `gfx1100` 上使用 FP16、`batched_gemm=True` 和大于 1 的批量时，训练默认启用 `wave_forward`。输入尺寸为 640 且未启用 MIOpen 卷积时，YOLOv8n、YOLO11n、YOLO26n 的检测、实例分割、姿态估计和旋转框检测模型（共 12 个）会自动启用混合精度反向、异步标注上传、延迟损失回读、WMMA 反向、带边框输入、融合 BN 和小图权重转置，通用 `split_k_budget=64`。其他配置默认保留 FP32 反向和 `split_k_budget=0`。混合精度和归约顺序会影响浮点结果。用 `amp_backward=False` 保留 FP32 反向，用 `wave_forward=False` 关闭自动选择这套配置。

在 AMD Radeon PRO W7900D（`gfx1100`）上使用上述 FP16、640、WMMA 前反向配置并指定 `batch=8` 时，训练器按模型自动补充下表中的参数。普通训练无需调参缓存。例如 `yolo train model=yolo11n.pt data=coco.yaml batch=8 imgsz=640 amp=fp16`。YOLOv8n 的检测、分割和姿态沿用通用配置。

| 模型 | 自动补充的参数 |
|---|---|
| YOLO11n、YOLO11n-seg | `batch_attention=True compact_c3k2=True` |
| YOLO26n | `batch_attention=True loader_workers=4` |
| YOLO26n-seg | `batch_attention=True` |
| YOLO11n-pose | `batch_attention=True split_k_budget=128` |
| YOLO26n-pose | `batch_attention=True packed_rle=True` |
| YOLOv8n-obb、YOLO11n-obb | `obb_tiles_mib=1024` |
| YOLO26n-obb | `obb_tiles_mib=1024 batch_attention=True` |

用 `nano_defaults=False` 关闭上表的自动选择，保留通用优化和手动设置。OBB 图块缓存按需使用最多 1 GiB 主机内存，可用 `obb_tiles_mib=0` 单独关闭。

[W7900D 上 12 个 Nano 模型的训练测速](reports/nano-speed-w7900d.md)使用显式参数复测了上表的配置。相对通用优化，6 个检测、分割和姿态模型提升 3.65%～12.36%，3 个旋转框模型提升 71.67%～72.71%。其余 3 个模型只测了通用配置。前三类任务各用 5,000 张图，旋转框用 1,411 张图。

命令行或 `cfg` 指定的值优先，配置写入 `args.yaml` 或 `resume.yaml`。沿用旧配置时，显式的 `amp_backward=False` 会保留原反向精度。独立 `val` 保留原默认值。`hip_graph`、`miopen_conv` 和性能诊断默认关闭。关闭 `uint8_input` 会关闭 `async_upload`，关闭 `conv3x3` 会关闭 `spatial3x3`。

启用 FP16 反向时，检测和实例分割的损失缩放初始值与上限均为 16384，姿态模型初始值为 8192。FP16 梯度溢出后，训练器将缩放减半，按原增强顺序重算当前梯度累积组，BN 运行统计只更新一次。缩放降到 1 后梯度仍异常时进入非有限值恢复流程。连续成功更新 2000 次后，缩放可翻倍至上限。断点续训恢复缩放和连续成功次数，旧检查点缺失该计数时从零开始，缩放超过当前上限时按上限恢复。

| 参数 | 作用 |
|---|---|
| `loader_workers=8` | 常驻线程池并行读取、解码和增强同一训练批次内的图片。设为 0 关闭，线程数不超过 batch 和训练集大小。`workers` 仍控制 OpenCV 内部线程。 |
| `cache_labels=True` | 训练时首次读取后在内存中保留解析后的检测、分割、姿态和旋转框原始文本标注。缺失文件按空标注缓存，训练中更换标签需重启进程。 |
| `profile=True` | 按轮写入 `profile.csv`，统计训练吞吐、数据准备、预取等待、图片上传、前向、损失、TAL、反向、优化器与 EMA、验证和保存耗时。 |
| `check_data=True` | 按批写入 `batches.csv`，记录增强后的像素和标签指纹。同一构建下核对数据顺序及增强结果。计算指纹有额外开销，正式测速时关闭。 |
| `batched_gemm=True` | 普通卷积使用 rocBLAS 批量矩阵乘法，反向分块累加权重梯度，各层默认共用 144 MiB 工作区。单图保留原路径。浮点累加顺序可能产生微小差异。 |
| `parallel_tal=True` | 检测、实例分割、姿态与旋转框任务共用并行候选筛选和冲突处理。YOLO26 分割先取 21 或 30 个候选再按掩码重排，姿态保留关键点评分和尺度筛选。设为 `False` 可对照串行匹配。 |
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
| `split_k_budget=64` | 在 Split-K 开启时，按工作区能容纳的图片数限制分片总数。每张图至少保留一份，设为 0 不限制。调整分片数可能改变浮点累加误差。 |
| `gather_upsample=True` | 默认关闭。两倍最近邻上采样反向时，每个输入元素汇总对应的 2×2 梯度，保留其他分支的贡献。双线性插值和其他倍率沿用原路径。 |
| `compact_c2f=True` | 默认关闭。C2f 拼接直接使用完整的首层输出，只为首个瓶颈块单独提取后半通道。C3k2 和 C2PSA 不受影响。 |
| `share_head_cols=True` | 默认关闭。训练 YOLOv8 检测头时，框和分类分支的首层卷积共享同一份展开和精度转换结果。使用 MIOpen 原生卷积时不共享。 |
| `async_gt=True` | 前向计算前将目标标注复制到双缓冲的页锁定内存，异步上传，计算损失前等待就绪。空标注跳过上传，稠密标签和分割掩码沿用原路径。 |
| `defer_loss=True` | 将各批损失和正样本数随梯度范数一起回读，更新参数前检查每批损失。输出进度或积累满 64 批时提前取回。验证仍逐批检查。 |
| `wave_bn=True`、`fused_bn=True` | 训练 BN 使用 32 线程归约，满足对齐要求时合并多块统计量汇总和归一化。 |
| `wave_forward`、`wave_dw`、`wave_dx` | 在 gfx1100 上分别用 WMMA 计算 FP16 卷积前向、权重梯度、输入梯度，均用 FP32 累加。后两项需开启 `amp_backward`。不适用的形状沿用原矩阵乘法。 |
| `direct_dx3x3`、`wave_stride2`、`small_dx` | 在输出面积至少 4096 的普通 3×3 卷积中直接求输入梯度，跳过 dCol。步长 1 支持 FP32 和 WMMA，步长 2 仅支持 WMMA。输入输出通道上限 `dx_max_channels` 默认为 80。上述 12 个模型的完整配置还会启用 `small_dx`，覆盖步长 1 的 40×40 特征图。 |
| `padded3x3`、`transpose_dx` | 在支持的 3×3 卷积中让前向和权重梯度复用一份带边框的输入。在输出面积不超过 1600 时，先转置权重再计算输入梯度。 |
| `cache_images_mib=0` | 默认不缓存解码图像。正值限制训练图像缓存占用的主机内存，单位 MiB。超出预算的图像按需解码。 |
| `val_prefetch=True` | 训练中的验证默认跟随 `prefetch`。独立验证可指定 `val_prefetch=True loader_workers=8` 并行加载下一批。 |
| `hip_graph=True` | 用 HIP Graph 重放梯度范数计算。动态损失缩放或累积次数导致系数变化时重建。 |
| `miopen_conv=True` | 对 3×3 普通卷积按形状缓存 MIOpen 方案。FP32 训练使用原生前反向，AMP 保留原前向，仅替换 FP32 反向。开启 AMP 反向时优先使用原混合精度路径。无法创建方案时回退并记录日志。 |
| `profile_layers=100` | 从每轮第一批开始每 100 批采样卷积、深度卷积、BN、注意力和 RLE 层的前反向耗时。0 表示关闭。采样批次末尾有一次额外同步。 |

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
# 以 grouped 组为基线，分别测试上采样、C2f、检测头共享和三项全开，第二次倒序运行
.\tools\train-speed.ps1 -Compare features -Images 5000 -Batch 8 -LoaderWorkers 8 -Epochs 1 -SkipEpochs 0 -Repeat 2
# 以 grouped 组为基线，分别比较 GT、Loss、GT + Loss、BN、输入梯度和第二阶段全开
.\tools\train-speed.ps1 -Compare phase2 -Images 5000 -Batch 8 -LoaderWorkers 8 -Epochs 1 -SkipEpochs 0 -Repeat 2
# 比较原 grouped 配置和当前训练默认值。改用 -Compare wmma 可分步测试前向、反向及组合
.\tools\train-speed.ps1 -Compare optimized -Images 5000 -Batch 8 -Epochs 1 -SkipEpochs 0 -Repeat 2
```

`-Compare` 还支持 `prefetch`（默认）、`gemm`、`tal`、`both`、`all`（原五组对照）、`loader`、`gpu`、`graph` 和 `native`。调优时可传 `-BatchSizes 4,8,16,24,32,48,64 -ThreadCounts 4,6,8`。原始记录在 `tuning.csv`。`ranking.csv` 按吞吐中位数排序，排除跳过更新、发生内核回退或重复测试间更新次数不一致的配置。不同 batch 会影响归一化统计、梯度累积和更新次数。调优结果只用于速度选择。

固定配置对照写入 `summary.csv`。可用 `-LayerInterval 100 -ProfileStages` 单独定位热点，或用 `-CheckData` 核对 GPU 实际归一化输入和标注。测速时关闭这些诊断。`Retries` 记录 AMP 溢出重算次数，耗时计入训练时间，`Overflows` 只统计跳过的更新。还需检查 `Steps`、`NativeFallbacks`、`GroupedFallbacks` 和训练损失。输入指纹一致不能保证浮点运算结果或最终精度一致。

### 12 个 Nano 模型的性能分析与调优

以下命令使用同一构建目录的程序和运行时，默认覆盖检测、分割、姿态和旋转框。需要本地权重及 COCO、COCO Keypoints、DOTA v1 数据集。可加 `--models yolo26n-pose yolo11n-obb` 只运行指定模型。

```powershell
. .\build-windows-rocm-10.2.0\WindowsEnvironment.ps1
py tools/nano-speed.py profile --images 512
py tools/nano-speed.py tune --images 512 --repeat 2
py tools/nano-speed.py profile --images 512 --cached
py tools/nano-speed.py compare --images 512 --repeat 3
```

- `profiles.csv` 汇总等待、解码、增强、GPU 阶段耗时和热点层。解码时间含文件读取和原图缓存查询，增强时间包含标注处理。两项均为线程累计值。掩码重排属于 TAL，掩码损失及 RLE 前向属于总损失。各阶段有重叠。
- `layers.csv` 包含前向路径、反向 WMMA 实际覆盖的图像数和卷积中间矩阵、工作区的逻辑字节数。共享缓冲可多次计入，这些数值无法表示显存峰值。
- 普通 `profile` 使用训练默认值。`tune`、`compare` 和 `profile --cached` 使用 `nano_defaults=False`，避免自动配置干扰基线或叠加到候选参数上。通过复核的缓存配置也包含此开关。
- `tune` 先用通用配置预热一轮，再按组尝试可选配置，固定 FP16、种子 42、默认 batch 8 和输入尺寸 640。每次从同一份权重开始，独立核对增强后输入，再交替跑基线和候选配置。真正跳过更新、回退或统计异常时不采纳该次结果。自动重算会计入总训练时间并单独记录。只有每组配对都更快且吞吐比中位数至少提升 2% 才缓存候选，否则写空配置。训练统计检查无法替代验证集精度测试。
- `tune` 和 `compare` 在 `summary.csv` 中分别列出基线和候选吞吐中位数。无候选时仍重复实测基线，标记为 `baseline_only`，提升率留空。失败模型标记为 `failed` 并记录原因。只有通过复核的行提供 `cfg`。
- `runs/nano-speed` 下的 `summary.csv` 给出匹配 GPU、程序、模型、样本清单和训练参数的缓存路径。正式训练时用 `cfg=<该路径>` 加载，后置命令行选项可覆盖。更换样本数后需重新调优，DOTA 最多取本地可用张数。多次测量的单轮耗时不含验证与保存。

除上表自动启用的参数外，以下选项默认关闭。`wave_tile=0` 保留原有内核选择。各项也可以单独开启对照。

| 参数 | 作用 |
|---|---|
| `obb_tiles_mib=1024`、`obb_grad=True` | 限制翻转缩放后的训练图块缓存预算，单位 MiB。ProbIoU 一次计算五个偏导，近奇异矩阵回退。 |
| `packed_rle=True` | YOLO26 姿态合并两个头的 RealNVP 批次，排除不可见点，保留各头独立归一化。 |
| `async_masks=True async_gt=True` | 分割归属图随标注异步上传。 |
| `batch_attention=True attention_tile=128` | 跨头批量矩阵乘法和并行 Softmax。分块时反向重算注意力，设为 0 可保留完整矩阵。 |
| `compact_c3k2=True` | 复用 C3k2 的完整输入，减少切片。 |
| `wave_tile=16` 或 `32` | 对齐条件满足时调整 WMMA 前向输出分块宽度。 |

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
