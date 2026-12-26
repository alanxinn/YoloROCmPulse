# 全量训练记录

从项目根目录运行 `bash tools/full-status.sh` 查看队列和最新结果。命令会刷新 `runs/full/status.csv` 和可离线打开的 `runs/full/report.html`。后台报告进程每分钟刷新一次服务器文件，下载后的本地快照保持原样。训练保存在 `runs/full/<模型名>/`，与之前的小样本验证隔离。

每组以官方预训练权重开始，先在完整验证集计算基线，然后全量微调。每个模型最多 100 轮，验证分数连续 10 轮没有改善就早停。深度估计按 RMSE 最小化，其余按对应指标最大化。训练使用单卡 0，FP16 卷积、AdamW、余弦学习率，关闭随机增强。深度初始学习率 0.00003，其他任务 0.00005。每轮保存 last.ckpt，最优权重保存在 best.safetensors。若微调表现比初始权重差，应对照 baseline/ 日志保留原始模型。不同任务的指标不能跨任务比较。

- 检测、实例分割使用 COCO 2017，训练 118287 张、验证 5000 张。两者共用原始图像和多边形标签，检测从多边形取外接矩形。
- 关键点使用 COCO-Pose，训练 56599 张、验证 2346 张。
- 深度估计使用 NYU Depth V2，训练 795 张、验证 654 张。
- 旋转框使用 Ultralytics 的 DOTAv1，训练 1411 张、验证 458 张，只有文件校验且数量匹配才会调度。
- 分类 ImageNet-1K 和语义分割 Cityscapes 共 20 组已暂停，等用户提供数据后另行启动。

图像尺寸 640。深度 n/s/m/l/x 从 20/18/10/8/6 起步，分割从 24/16/10/8/6 起步，其他运行中的任务从 32/24/12/10/8 起步。显存不足时减少物理 batch，保持 GPU 训练。队列优先处理小规格，跳过数据或权重还未到位的条目，后续重新扫描。计划文件为 control/plan，日志见 logs/，完成与失败标志见 control/*.done 和 control/*.failed。第一项 YOLO26n-depth 的第 1 轮先单独启动，随后从 last.ckpt 接着训练到总计最多 100 轮。probes/ 仅为性能排查，不计入全量训练。

YOLO26n-depth 的首轮使用 batch 14。验证阶段曾出现显存不足，修复显存池复用和部分算子后，后续轮次以 batch 10 继续，梯度累积 6 步。第 11 轮达到早停条件。完整验证集的原权重 RMSE 为 0.94582 米，微调最佳为第 1 轮的 1.12391 米，建议继续采用原权重。各指标只用于同一项目、同一数据与同一验证器下的比较。

如果服务器重启并且项目保留，可在项目根目录再次执行下列命令。各脚本使用文件锁避免同一队列重复运行，训练进程从最近保存的完整轮次恢复。已失败任务需要处理日志中的具体错误再清除对应的 failed 标记。

```bash
mkdir -p runs/full/{control,baseline,logs} weights datasets
bash tools/full-train.sh plan
nohup bash tools/full-data.sh >> runs/full/logs/data.log 2>&1 </dev/null &
nohup bash tools/full-weights.sh >> runs/full/logs/retry.log 2>&1 </dev/null &
nohup bash tools/full-train.sh >> runs/full/logs/queue.log 2>&1 </dev/null &
nohup bash tools/full-report.sh >> runs/full/logs/report.log 2>&1 </dev/null &
bash tools/full-status.sh
```

上游提供的模型与标签来自 Ultralytics assets。COCO 图像包来自 pcuenq/coco-2017-mirror，核验了发布的 SHA-256 及实际样本数。训练脚本、日志、检查点和数据保存在服务器 /root/YoloTrain-ROCm。
