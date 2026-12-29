# 与上游 Ultralytics 8.4.264 的训练对齐记录

参考：`ultralytics/ultralytics` 8.4.264（commit b068cee）的 `engine/trainer.py`、`engine/validator.py`、
`utils/torch_utils.py`、`utils/loss.py`、`optim/muon.py`。

## 已对齐（本次修改，见 `src/train/engine.hpp`、`src/train/optim.hpp`）

| 项目 | 上游行为 | 本地实现 |
|------|----------|----------|
| 优化器自动选择 | `iterations = ceil(nb/max(batch,nbs))*epochs`；`>10000` 选 MuSGD（lr0=.01, momentum=.9），否则 AdamW | 相同（`engine.hpp` build 段） |
| auto 模式 momentum | auto 时强制 `momentum=0.9`（覆盖 args 默认 0.937） | 相同（显式 `momentum` 仍生效） |
| AdamW 默认学习率 | 未指定 `lr0` 时 `lr_fit = round(0.002*5/(4+nc), 6)` | 相同 |
| accumulate | `max(round(nbs/batch),1)`，上限 `len(train_loader)*epochs` | 相同（用户显式指定 `accumulate` 时不再截断） |
| weight_decay 缩放 | `wd *= batch*accumulate/nbs` | 相同 |
| warmup 上限 | `min(warmup_epochs, epochs-1)*nb` | 相同 |
| warmup 斜坡 | accumulate 1→acc0、momentum 0.8→mom 按迭代线性 | accumulate、momentum 已按迭代斜坡；lr 见下方“有意差异” |
| MuSGD 混合比 | muon 分量 0.2、SGD 分量 1.0（`trainer.py` 中 MuSGD 分支） | 相同（原为 0.5/0.5，已改） |
| MuSGD head boost | 最终 head 的 `cv3`/`one2one_cv3`（及 segment proto/semseg）参数 lr×3 | 相同（`Param.lrScale`，按 `Network::headIndex` 前缀匹配） |
| MuSGD muon 适用维度 | ndim ∈ {2, 4} 的矩阵 | 相同（原仅 4D，已扩展 2D） |
| AMP loss scale | GradScaler 默认 init_scale=65536、growth_interval=2000 | 相同（原 128/200，已改） |
| 默认 lr 调度 | `default.yaml:33` 为 `cos_lr: False`，默认**线性**衰减 `max(1-x/epochs,0)*(1-lrf)+lrf`；`cos_lr=True` 时 one_cycle 余弦 1→lrf | 已对齐（2026-12-29 修正，原记录「默认 True 一致」有误）：本地默认改为 `False` 线性（分母 `epochs`，与上游同式）；`cos_lr=True` 余弦 one_cycle 与上游同式 |
| EMA | `decay*(1-exp(-step/2000))`，decay=.9999 | 原本一致 |
| close_mosaic 默认 | 10 | 原本一致 |

## 有意差异（单卡/HIP 简化，保留）

1. **warmup 用 lr 斜坡代替 bias_lr 斜坡**：上游在 warmup 期间将 bias 参数组的 lr 从
   `warmup_bias_lr`(0.1) 斜坡到 `lr0*lf(epoch)`，同时其余组 lr 不变。本地优化器没有参数组
   lr 的概念，改为对整体 lr 做 `min(1, step/warm)` 斜坡，效果近似。
2. **不冻结 `.dfl`**：上游始终冻结 `.dfl` 卷积；本地模型无独立 DFL 卷积（16 个 bin 在
   head 的 dfl 投影中内联处理，见 `src/model/heads.hpp`），无可冻结对象。
3. **AMP 溢出处理**：本地 fp16 溢出时降低 loss scale 并跳过该步（`optimizer.step` 返回 -1）；
   上游 OOM 时减半 batch 重试、NaN 时从 `last.pt` 重载 EMA。
4. **参数组的 weight-decay 归属**：上游按参数名规则（bias、BN、logit_scale 不衰减）分组；
   本地沿用 `Param.decay` 标志（仅随机初始化的 conv/linear 权重衰减，bias/BN 不衰减），
   效果与上游分组一致，仅实现方式不同。
5. **MuSGD head boost**：已移植（见上表）。

## 验证

Windows/HIP（gfx1100，Radeon PRO W7900D）冒烟：

- `runs/align-smoke/train`：`optimizer` 自动解析为 AdamW，`lr=0.002`（nc=1 时 lr_fit=0.002），
  accumulate 截断为 `nb*epochs=4`，1 epoch 训练+验证正常。
- `runs/align-smoke/musgd`：显式 `optimizer=MuSGD`，`lr=0.01`，训练正常。

Linux 上可用 `tools/align-upstream.sh`（已重写为使用 `bin/yolo` CLI 与 `runs/align` 布局）
生成与上游同参数的小规模训练结果做逐 epoch 对比。
