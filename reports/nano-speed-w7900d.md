# W7900D 上 12 个 Nano 模型的训练吞吐

2027-01-01 在 Windows、ROCm 10.2.0 和 AMD Radeon PRO W7900D（`gfx1100`，49,136 MiB）上复测。基线已启用通用训练优化，表中增益仅衡量各模型额外参数的效果。9 个模型通过配对复测，另外 3 个模型只测了基线。

## 每秒训练图片数

| 模型 | 通用配置 (img/s) | 专用配置 (img/s) | 配对增益 | 额外参数 |
|---|---:|---:|---:|---|
| yolov8n | 341.57 | — | — | 沿用通用配置 |
| yolo11n | 242.04 | 253.93 | +4.91% | `batch_attention=True` `compact_c3k2=True` |
| yolo26n | 195.21 | 211.09 | +8.13% | `batch_attention=True` `loader_workers=4` |
| yolov8n-seg | 215.48 | — | — | 沿用通用配置 |
| yolo11n-seg | 172.91 | 179.22 | +3.65% | `batch_attention=True` `compact_c3k2=True` |
| yolo26n-seg | 135.63 | 142.12 | +4.78% | `batch_attention=True` |
| yolov8n-pose | 223.72 | — | — | 沿用通用配置 |
| yolo11n-pose | 176.13 | 183.24 | +4.04% | `batch_attention=True` `split_k_budget=128` |
| yolo26n-pose | 74.12 | 83.28 | +12.36% | `packed_rle=True` `batch_attention=True` |
| yolov8n-obb | 51.28 | 88.04 | +71.67% | `obb_tiles_mib=1024` |
| yolo11n-obb | 51.07 | 88.03 | +72.36% | `obb_tiles_mib=1024` |
| yolo26n-obb | 50.96 | 88.02 | +72.71% | `obb_tiles_mib=1024` `batch_attention=True` |

三个旋转框模型均启用了 1 GiB 的主机内存图块缓存，吞吐从约 51 img/s 提高到约 88 img/s。YOLO26n-obb 还启用了批量注意力，表中给出的是组合收益。其他任务中 YOLO26n-pose 提升最大，达到 83.28 img/s。

## 测量方法

- 检测和分割使用 COCO，姿态使用 COCO Keypoints，各取训练清单前 5,000 张。旋转框使用本地 DOTAv1 全部 1,411 张训练图。每轮分别完成 79 和 23 次优化器更新。
- 各模型每次从相同权重开始，训练 1 轮。固定 `batch=8 imgsz=640 amp=fp16 seed=42 optimizer=AdamW lr0=0.0001 workers=8`，使用 `augment=True mosaic=1 mixup=0 close_mosaic=0`，关闭验证和保存。
- 有候选参数时，先单独核对两组增强后的输入和标注指纹，再交替计时两对，第一对先跑基线，第二对先跑候选。无候选时，预热一次后计时两次基线。共计时 42 轮，另有 18 轮指纹检查和 3 轮预热。全部 63 轮均未出现 AMP 重算或跳过更新。
- 每轮吞吐为实际图片数除以 `results.csv` 中的训练秒数，不含进程启动时间。两列吞吐分别取中位数。配对增益先对每对计算吞吐比，再取中位数并减 1，因此用表中两列直接相除可能略有差异。
- 只有两对都更快、配对增益至少 2%、训练统计通过检查且没有跳过更新或内核回退，才采纳候选。破折号表示没有候选对照。每组仅测两次，结果会受系统负载和文件缓存影响。本次未评估 mAP，历史精度记录见 [ROCm 10.2.0 验证报告](verify-n-results-10.2.0.md)。

## 使用和复测

本次测速显式传入表中参数。后续加入的自动选择逻辑沿用了这些组合，其触发条件和覆盖方式见 [训练性能分析](../README.md#训练性能分析)。普通训练可在 `args.yaml` 或 `resume.yaml` 中核对实际参数。要单独关闭按模型自动选择，可传 `nano_defaults=False`。

如需在本机重新搜索并复测，准备好本地权重、数据集和对应的 Windows 构建后，在仓库根目录运行以下命令。

```powershell
. .\build-windows-rocm-10.2.0\WindowsEnvironment.ps1
py tools/nano-speed.py tune --images 5000 --repeat 2
py tools/nano-speed.py compare --images 5000 --repeat 2
```

[`nano-speed.py`](../tools/nano-speed.py) 在两种模式下均关闭自动选择，避免把专用参数带入基线。`compare` 读取同一环境下 `tune` 写入的缓存。重新搜索可能选出不同组合，请核对 `runs/nano-speed/<时间戳>/summary.csv` 中的 `candidate` 和 `runs.csv` 中的逐轮记录。
