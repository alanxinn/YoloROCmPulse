# 训练算法实现差异对照（YoloROCmPulse vs Ultralytics）

- **对照基准**：`ultralytics` 官方仓库 commit `b068cee`（版本 8.4.264），与 `reports/upstream-alignment.md` 保持一致。
- **本地代码**：`src/train/{engine,loss,detection_loss,dense_losses,geometry,metrics,optim,rle,similarity}.hpp`、`src/data/data.hpp`、`src/model/*`。
- **上游导出**：`git show b068cee:<path>` 导出到临时目录逐文件比对，不改动 `E:\gitproject\ultralytics` 工作区。
- **分类约定**：
  - ✅ **已对齐**：数值与行为一致（含等价实现）。
  - 🟡 **有意差异**：为 GPU/单文件实现或性能做的等价替换，行为一致或差异可忽略。
  - 🔴 **尚未对齐**：存在真实行为差异，可能影响收敛或指标。
- 本报告聚焦**训练算法**（标签分配、损失、训练循环、数据增强、指标）。模型结构、导出、推理路径的差异不在范围内。
- 与 `reports/upstream-alignment.md` 的分工：该文件记录「对齐进度与决策」，本文件记录「逐项差异清单」。重叠处以本文件为准并回链。

---

## 修复进度（主会话分发，一项一个新会话，2026-12-29 启动）

| # | 任务（对应 §7 优先修复建议） | 状态 |
| --- | --- | --- |
| 1 | §4.2 默认 lr 调度：`cos_lr` 默认对齐上游 `False` + 回改 `upstream-alignment.md` 第 21 行 | ✅ 已修复并验证（2026-12-29） |
| 2 | §1.2 TAL 候选选择：全局 topk + `count==1` 去重（冲突 anchor 丢弃） | ✅ 已核实无需修改（2026-12-29，原描述为误读，见 §1.2） |
| 3 | §6.5/§1.4 Pose OKS 面积因子 0.53（assigner + metrics 两处） | ✅ 已修复并验证（2026-12-29，见 §1.4/§6.5） |
| 4 | §6.5 Seg 指标评估范围：全图 mask_iou 代替仅框内统计 | ✅ 已核实为误读并回改为精确对齐上游（2026-12-29，见 §6.5） |
| 5 | §1.4 Pose 标签分配 level_range `(2.0, 12.0)` 门控 + 空回退 | ✅ 已修复并验证（2026-12-29，见 §1.4） |
| 6 | §1.3 widen_thin_boxes / min_stride 门控 | ✅ 已修复并验证（2026-12-29，见 §1.3） |
| 7 | §3.2 Seg 损失聚合（crop_mask BCE 分母、overlap_mask、语义分支） | ✅ 已修复并验证（2026-12-29，见 §3.2） |
| 8 | §5.4 增强缺失：RandomPerspective（translate/scale）、CutMix、CopyPaste、flipud、bgr | ✅ 已修复并验证（2026-12-29，见 §5.4；CutMix/CopyPaste 为有意偏差） |
| 9 | §6.5 Classify fitness `(top1+top5)/2` | ✅ 已修复并验证（2026-12-29，见 §6.5） |
| 10 | §4.7 freeze 列表/模块名语法 + §4.8 robustness（NaN 重试 / OOM 减半 / final_eval） | ✅ 已修复并验证（2026-12-29，见 §4.7/§4.8；OOM 减半与 final_eval 为有意偏差） |

状态标记：⬜ 待处理 / 🔧 进行中 / ✅ 已修复并验证 / ⚠️ 部分完成（见备注）。

---

## 1. 标签分配（Task-Aligned Assigner）

上游：`ultralytics/utils/tal.py`；本地：`src/train/detection_loss.hpp`。

### 1.1 总体参数

| 参数 | 上游 | 本地 | 状态 |
| --- | --- | --- | --- |
| topk（检测 one2many） | `tal_topk=10`（`v8DetectionLoss.__init__`） | `K = one ? 1 : 10` | ✅ |
| topk（E2E one2one） | `tal_topk=1`（`E2EDetectLoss`）或 `tal_topk=7, tal_topk2=1`（`E2ELoss`） | 同上（`K=1`） | ✅ |
| alpha | `0.5` | `0.5f` | ✅ |
| beta | `6.0` | `6.0f` | ✅ |
| eps | `1e-9` | `1e-9f` | ✅ |

### 1.2 候选选择与去重

- ✅ **全局 topk vs 插入排序 top-K（2026-12-29 核实：原 🔴 描述为误读，本地实现与上游语义一致，无需修改）**
  - 重读上游 `tal.py`（b068cee）后确认：`select_topk_candidates`（tal.py:264-289）中 `count_tensor = torch.zeros(metrics.shape)`，形状 `(b, n_max_obj, h*w)`，`scatter_add_(-1, topk_idxs, ...)` 沿**每个 GT 自己的 topk 列表内部**累加。由于 `torch.topk` 返回互不重复的索引，每个 `(b, gt)` 切片的计数只可能是 0 或 1——这**不是跨 GT 去重**。其真实作用是：`get_pos_mask`（tal.py:213）传入 `topk_mask=mask_gt.expand(-1,-1,topk)`，无效 GT 的 `topk_idxs` 被 `masked_fill_(~topk_mask, 0)` 全部填成索引 0，使索引 0 的计数等于 topk（>1），从而 `count_tensor.eq_(1)` 把整个无效 GT 行清零（配合 tal.py:280-281 的 eps 判空逻辑，效果等价于丢弃无有效候选的 GT）。
  - 跨 GT 冲突（一个 anchor 被多个 GT 选中）由 `select_highest_overlaps`（tal.py:384-415）单独解决：每 anchor 只保留一个正样本，冲突时按 `overlaps.max(1)`（最大 IoU）决出胜者——这正是本地 `match` 循环（`detection_loss.hpp:140-165`）的行为（pose 分支按 score 决胜，对应上游 pose 用 OKS 作 overlap 进入同一机制）。
  - 唯一的实现差异：上游对整行 `align_metric` 取全局 topk 后再 `mask_topk.mul_(mask_in_gts)`（tal.py:279、215），本地只对框内候选排序取前 K。但 `get_box_metrics`（tal.py:243-245）把 align_metric scatter 进全零张量，**框外候选的 metric 恒为 0**；且 Seg 分支显式 `+ self.eps` 保证零 metric 对也可入选（tal.py:475）。因此两种做法只在「框内候选不足 K 个、且框外存在零 metric 占位」的平局场景下有差异——上游会用零 metric 的框外 anchor 占满 topk（随后被 `mask_in_gts` 相乘清零，等效于不选），与本地「只从框内选」结果相同。✅ 语义等价。
  - one2one 分支（上游 `E2EDetectLoss` tal_topk=1 / `E2ELoss` tal_topk=7+topk2=1，loss.py:1151-1177）：本地 `K = one ? 1 : 10` 已覆盖 `tal_topk=1` 情形（topk2 机制本地未实现，属 §1.2 之外的 E2E 调度差异，不在本任务范围）。
  - pose/seg/obb 分支：上游 `PoseTaskAlignedAssigner` / `SegTaskAlignedAssigner` / `RotatedTaskAlignedAssigner`（tal.py:418、455、515）均继承 `TaskAlignedAssigner` 并复用同一个 `get_pos_mask`/`select_topk_candidates`，冲突解决同样是 `select_highest_overlaps`；本地各分支共用同一候选循环与 match 循环，结论与检测一致。
  - 已在 `detection_loss.hpp` 候选循环处补充注释说明「框内过滤 vs 全局 topk+AND mask 等价」的原因（仅注释，无行为变更）。

- 🟡 **对齐分数归一化**
  - 上游：`align *= pos_overlaps / (pos_align + eps)` 然后 `amax(-2)`（按 GT 维度取最大）。
  - 本地：`top[k] * best / (top[0] + 1e-9f)`。
  - 两者数学上等价（都是 `align * IoU / max(align)` 的归一化），仅实现方式不同。✅

### 1.3 细粒度 stride 选择（widen_thin_boxes / min_stride）

- ✅ **已修复并验证（2026-12-29）**
  - 上游：`widen_thin_boxes` 先按 `reach = 2*(reg_max-1)`（无 DFL 头取 30）逐层晋升最细 stride（`long > reach*fine && short > coarse/3` → 取 `coarse`），再以 `floor = (stride*1.001).clamp(min=stride_val)` 加宽两边（`stride_val = stride[1]`，标准金字塔为 16），`short >= floor` 时不门控（`min_stride=0`）；候选需满足 in-box（用加宽后的框）且 `anc_strides >= min_stride`。加宽只作用于候选选择的副本，IoU/overlap 仍用原始框。
  - 本地（`src/train/detection_loss.hpp`）：已按上游语义实现——stride 列表从网格推导（`S/xs[i].w`，与内核 `stride = S/t.w` 一致），`reach`/`stride_val` 同上；逐 GT 计算 `minStride`、`floorSide`、加宽边 `ww/hh`；in-box 测试与 `minStride > 0 && stride < minStride` 门控用于主候选循环、pose `anyGated` 预扫描（上游 pose 先调 super() 再做 level_range 门控）及 obb 旋转框路径（加宽 w/h 进入旋转投影）；`boxOf(o)` 的 IoU 保持原始框。
  - 影响：细长框（行人、杆状物）不再被分配给过细的 stride 层；短边 < 16px 的 GT 先加宽到 floor 再选候选。标准 8/16/32 金字塔下 `stride_val=16`，原固定阈值 `o.w < 8 ? 16 : o.w` 被完整语义取代。
  - 验证：构建 + ctest 通过；detect/seg/pose 冒烟（imgsz=64, 1 epoch）无 NaN。seg 冒烟 `train_loss=41.9086`、`val_loss=5.98308` 与 Task 4 基线一致——smoke GT 框 24×20px（`short=20 >= floor=16 → minStride=0`，加宽后等于原框），本修复只改变细长/长框的候选集，符合预期。

### 1.4 Pose 标签分配

- ✅ **level_range 门控已修复（2026-12-29）**
  - 上游 `PoseTaskAlignedAssigner.select_candidates_in_gts`（`tal.py`，b068cee）：`level_range=(2.0, 12.0)`，`side = sqrt(w*h)`；anchor 通过门控当且仅当 `2*stride <= side <= 12*stride`，且最细/最粗金字塔层（`stride == s.min()` / `s.max()`，对全部层取最值而非硬编码 8/32）始终开放。门控后若某 GT 无任何候选，则回退保留其全部框内（无门控）候选：`torch.where(gated.any(-1, keepdim=True), gated, mask)`。
  - 本地（`detection_loss.hpp`，仅 `pose && R==1` 分支，两遍实现）：预扫描置 `anyGated`（该 GT 是否存在通过门控的框内 anchor），主循环仅当 `anyGated && !gate(...)` 时跳过，精确复刻「空则回退」；最细/最粗 stride 由网格导出 `sMin = S / max(w)`、`sMax = S / min(w)`（整数除法与 kernel 的 `stride = S / t.w` 一致）。
  - 等价性说明：对标准 8/16/32 金字塔，新门控 `(side >= 2*stride || stride <= sMin) && (side <= 12*stride || stride >= sMax)` 与旧硬编码条件 `(stride > 8 && side < 2*stride) || (stride < 32 && side > 12*stride)` 的否定式逻辑等价；实际行为增量仅为空回退与对非 8/32 stride 的鲁棒性。pose smoke（imgsz=64，stride 仍为 8/16/32）train/val loss 与修复前逐位一致（门控等价 + 回退未触发），ctest 通过。

- ✅ **OKS 面积因子已修复（2026-12-29）**
  - 上游 `PoseTaskAlignedAssigner`：OKS 的 area = `box_area * 0.53`（`tal.py:449`，注释 "as in PoseValidator"，来自 xtcocoapi）。
  - 本地 assigner：已改为 `0.53f * o.w * o.h`（`detection_loss.hpp` OKS 累加处，附来源注释）；**损失函数侧保持原始面积**（`inv = 1/(8σ²·w·h + 1e-6)`），与上游 `KeypointLoss`（`loss.py:819` 用原始 area）一致，未改动（见 §3.1）。

### 1.5 Seg 标签分配

- 🟡 **mask IoU 候选数**
  - 上游 `SegTaskAlignedAssigner`：仅对每个 GT 的 `min(3*topk, anchors)` 个最佳 box-metric 对计算 mask IoU；overlap = `(iou + miou)/2`。
  - 本地：`candidates = 21/30`，`.5*(overlaps + miou)`。
  - 公式一致；候选数不同（上游 `3*topk=30`，本地 21 或 30），差异较小。✅/🟡

### 1.6 OBB 角度处理

- ✅ **标签侧角度归一化已对齐**：本地在标签加载时归一化（`data.hpp:201-208`：`angle<0` 或 `≥π/2` 时交换 w/h 并加减 π/2，规范到 `[0, π/2)` 且 w≥h）；上游在 `Format` 阶段经 `xyxyxyxy2xywhr` 规范化（`ops.py`：w 为长边、`theta` 归一到 `[-π/4, 3π/4)`，等价于 π 周期 + w≥h 约束）。两者参数化一致。
- ✅ **角度损失本身无周期问题**：本地 `agw * sin²(2Δθ)`（`detection_loss.hpp:224-227`）中 `sin²(2·)` 天然 π/2 周期；上游 `calculate_angle_loss`（`loss.py:1060-1062`）先按 π 包裹 `delta_theta` 再取 `sin²(2Δ)`——按 π 包裹对 `sin²(2·)` 无数值影响，两边等价。`agw = ag·exp(-log²(w/h)/9)` 亦一致（`lambda_val=3`）。
- 🟡 **DFL 目标未按预测角度折叠**：上游 `RotatedBboxLoss._iou_and_dist`（`loss.py:242-246`）在生成回归目标前做 `turns = round((pred_angle - angle)/(π/2))`，按 turns 交换目标 w/h 并把目标角度平移到离预测最近的等价形式（注释：避免 DFL 把预测拉向「另一种 w/h 形式」）；本地（`detection_loss.hpp:191-193`）直接用原始 `o.w/o.h/o.angle` 生成目标，无此折叠。影响：当预测角度落在标签角度 ±π/2 等价形式附近时，本地 DFL 目标可能指向「转 90° 的同形框」，回归目标略有歧义；因角度损失与 probiou 均 π/2 周期，影响有限。

---

## 2. 检测损失（box / cls / DFL）

上游：`ultralytics/utils/loss.py`（`v8DetectionLoss`）；本地：`src/train/detection_loss.hpp`、`src/train/loss.hpp`。

### 2.1 增益默认值

本地 `loss.hpp` 默认：`box=7.5, cls=0.5, dfl=1.5, pose=12, kobj=1, angle=1, rle=1, scale=1, ratio=0.8, dlog=1, dgrad=0.5, dlam=1`。
上游 `default.yaml`：`box=7.5, cls=0.5, dfl=1.5`（pose `kobj=1.0, pose=12.0` 等）。✅ 一致。

### 2.2 box（CIoU）与 DFL

- ✅ **DFL 已复核等价**：上游 `DFLoss.__call__`（`loss.py:105-116`）对 target clamp 到 `[0, reg_max-1-0.01]`，取左右 bin 的加权 `-log_softmax`，再对 4 条边 `.mean(-1)`；随后 `(dist * weight).sum() / target_scores_sum`（`loss.py:157`）。本地（`detection_loss.hpp:210-218`）：`r = min(R-1.01, max(0, target))`，对 4 条边 × 16 bin 求和但每边乘 `.25f`（= 对 4 边取平均），权重 `f = weight[i]/max(1, sum[0])` 与上游 `weight/target_scores_sum` 等价。target 单位均为 bin（距离/stride），一致。
- 🟡 **R==1 回退的归一化差异（仅非方形输入）**：上游非 DFL 路径将 `pred_dist*stride`、`target_ltrb*stride` 分别除以 `imgsz[1]`（W）与 `imgsz[0]`（H）后取 L1 平均（`loss.py:150-155`）；本地（`detection_loss.hpp:205-209`）统一除以 `S`。方形输入下完全一致；矩形输入（rect training）下 x/y 归一化分母不同，差异微小。

### 2.3 cls（BCE）

- ✅ 上游 `BCEClsLoss`：`pos_weight` 无、`BCEWithLogits` 按 `fg_mask` 平均后 ×`cls_gain`；本地同。✅

### 2.4 `return loss * batch_size`

- ✅ **已对齐（历史行为）**：上游 `v8DetectionLoss` 返回 `loss * batch_size`（长期存在的行为）；本地在 engine 侧用 `report.value * b.n` 补偿。记录为对齐，非 bug。

### 2.5 E2E / one2one 增益调度

- ✅ 上游：`o2m` 增益线性衰减 0.8 → 0.1（跨 `epochs-1` 次更新）；本地 `loss.ratio = 0.8f - 0.7f * t`（0.8 → 0.1）。✅ 一致。

---

## 3. Pose / Seg / OBB 损失分支

### 3.1 Pose（keypoint）

- ✅ **归一化已复核等价**：上游 `KeypointLoss`（`loss.py:314-322`）per-object 因子 `n_k / (visible+1e-9)`，再对 `(n_pos, n_k)` 全量 `.mean()` → 每 keypoint 有效权重 `1/(n_pos * visible)`；随后 `loss[1] *= hyp.pose`（`loss.py:753`）。本地（`detection_loss.hpp:232-257`）：`gain = poseGain * (1/sum[1]) / count`，`count` = 该 GT 可见 keypoint 数 → 每 keypoint 权重同为 `poseGain/(n_pos * visible)`。两者等价。
- ✅ **kobj BCE**：上游 `BCEWithLogitsLoss` 对 `(n_pos, n_k)` 取 mean 后 ×`hyp.kobj`（`loss.py:754, 826-827`）；本地 `gain = kobj * norm / nk` 对全部 `(pos, k)` 求和 = 同均值 ×gain。等价。
- ✅ **OKS 公式与坐标解码**：上游 `e = d / ((2σ)²(area+1e-9)*2)`，`area` 为**原始框面积**（`loss.py:819`，无 0.53 因子——0.53 只出现在 assigner，见 §1.4）；本地 `inv = 1/(8σ²·o.w·o.h + 1e-6)`。epsilon 量级差异可忽略。解码：上游 `2*x + (anchor-0.5)`（stride 单位，`loss.py:761-769`）≡ 本地 `ax + (2x-0.5)*stride`（像素，`detection_loss.hpp:253-255`）。
- ✅ **sigma 选择**：上游 `kpt_shape == [17,3]` 用 OKS_SIGMA 表，否则 `ones(nkpt)/nkpt`（`loss.py:691-698`）；本地 `nk == 17` 用同一张 COCO 表（`.026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089`，`detection_loss.hpp:249-250`），否则 `1/nk`。实际等价。
- ✅ **assigner 侧 OKS 面积已对齐**：本地 assigner 已改为 `box_area*0.53`（见 §1.4，2026-12-29 修复）；损失侧（本节上方）保持原始面积，与上游一致。

### 3.2 Seg（mask）

- ✅ **seg 损失聚合、crop_mask 边界、marea 归一化与 overlap_mask 已修复（2026-12-29）**
  - **聚合等价性**：上游 `v8SegmentationLoss.calculate_segmentation_loss`（`loss.py`，b068cee）：pred_mask = coef@proto → BCE(logits, none) → `crop_mask(pred_mask, mxyxy)` → `.mean(dim=(1,2)) / marea`（marea = 归一化框面积 `(w/imgsz)*(h/imgsz)`，**无 clamp**）→ 对正样本 anchor 求和 → `/ fg_mask.sum()`，再 `loss[1] *= hyp.box`（7.5）。每 anchor 损失 = `box_gain * Σ_框内BCE / (H_mask·W_mask) / marea / npos`；代入 `marea = w·h/S²`、`H_mask·W_mask = (S/4)²` 得 `= box_gain · (S²/H_mask) · Σ BCE / (w·h·npos)`，而 `S²/H_mask = 16`，与本地形式完全一致。本地（`detection_loss.hpp` seg 分支）已改为 `f = gain * float(S)*S / H / (o.w*o.h * fmaxf(sum[1],1))`：分子以 `S²/H` 写出（stride-4 proto 下恒等于 16，精确且不再硬编码），旧 `max(w*h, 16)` clamp 按上游移除。
  - **退化框保护**（唯一有意的数值偏差）：本地表标注允许零面积框（`data.hpp` `require(o.w >= 0 ...)`），上游 marea=0 会除出 inf/NaN；本地 `o.w*o.h <= 0` 时直接贡献 0。
  - **crop_mask 边界**：上游 `crop_mask`（`ops.py`）保留 `col >= x1m && col < x2m`、`row >= y1m && row < y2m` 的 mask 像素（远边严格 `<`），`mxyxy = box_px/imgsz * mask_dims`，用**原始（未加宽）GT 框**（Task 6 的 widen 仅作用于 assigner）。旧本地门控 `|4·col − o.x| <= o.w/2` 会保留 `4·col == x2` 的像素（远边 `<=`），且硬编码 scale 4；两处（seg 损失与 maskRank 打分，`detection_loss.hpp`）均已改为 mask 索引空间严格比较 `col < x1m || col >= x2m || row < y1m || row >= y2m`，边界由 `proto.w/S`、`proto.h/S` 换算。maskRank 路径对 yolo11n-seg（R=16）不激活，仅为一致性同步修改。
  - **overlap_mask（上游默认 True，`cfg/default.yaml`）：已实现**。上游 `polygons2masks_overlap`（`data/utils.py`）：area = 栅格化 mask 的像素数（`cv2.countNonZero`），按 area 降序填充（小实例后写入、覆盖大实例 → 像素 owner = 覆盖它的最小面积实例），且 instances 按同一排序重排使 mask 值 `i+1` = 排序后位置。本地：`data.hpp batch()` 在 mosaic/mixup 合并**之后**为每个输出图像构建 `owner` 缓冲（n×(S/4)²，值 = 全局 GT 索引 + 1）：取该图全部对象、以其 mask 行栅格化像素数为 area、`stable_sort` 降序后依次填充（与上游合并后由 Format 统一建 overlap mask 的时机一致；area 并列时上游 argsort 顺序不定，本地用稳定序）。损失侧（seg 分支与 maskRank 打分）改用 `truth = (owner[b*H+p] == m+1)`；per-object 二值 mask 保留不变（metrics 依赖，见 §6.5）。栅格化差异说明：上游全分辨率 fillPoly 后 resize 降采样，本地直接以 S/4 分辨率 fillPoly（既有差异，非本次引入）；owner 基于本地栅格结果构建，与本地 mask 自洽。
  - **sem_loss / DDP 零和 hack：N/A**。上游该分支仅当模型输出语义头（proto 为 tuple）时激活（BCEDiceLoss(0.5,0.5)，gain hyp.box）；`loss[1].add_((proto*0).sum()+...)` 是 DDP 未用梯度 hack。本地实例 seg 模型的 proto 无语义头，无对应场景；`dense_losses.hpp` 的 dense/semantic 分支为自研独立特性（§3.4），不在本对齐范围。
  - **验证**：seg smoke（imgsz=64，1 epoch，batch=2）train_loss 41.9086 → 38.4661，val_loss 5.98308 → 5.49828，无 NaN。变化符合预期：smoke GT 框（24×20 px，x∈[11,35]，y∈[8,28]）旧门控保留 mask 行 2..7，上游语义（远边严格 `<`，y2m=7）去掉第 7 行 → 框内像素 36→30，seg 损失相应下降；marea clamp（area=480>16）本就不活跃。单对象数据集上 owner ≡ per-object 二值 mask：临时置 owner=nullptr（回退 masks 路径）重跑得逐位一致结果（38.4661/5.49828）。pose smoke（12.9622/11.8483）与修复前逐位一致，共享代码无回归；ctest 通过。

### 3.3 OBB

- 🟡 **微小旋转框过滤**：上游 `v8OBBLoss` 过滤 `rw >= 2 && rh >= 2`（像素）的目标；本地无等价过滤。
- 🟡 **DFL 目标 π/2 折叠缺失**：见 §1.6（上游按预测角度折叠目标 w/h 与 angle，本地未折叠；角度损失与 probiou 本身 π/2 周期，影响有限）。

### 3.4 上游独有、本地无对应的损失

上游 8.4.264 存在但本地无对应实现：`VarifocalLoss`、`FocalLoss`、`SegmentLoss26`、`PoseLoss26`（RLE/flow 模型）、`E2EDetectLoss`/`TVPDetectLoss`、`DepthLoss26`、`SemanticSegmentationLoss`、`MultiChannelDiceLoss`/`BCEDiceLoss`。
（本地 `dense_losses.hpp` 的 dense/semantic/depth 分支为自研，非上游移植。）

---

## 4. 训练循环与优化器

上游：`ultralytics/engine/trainer.py`、`ultralytics/cfg/default.yaml`、`utils/torch_utils.py`；本地：`src/train/engine.hpp`、`src/train/optim.hpp`。多数基础项已在 `reports/upstream-alignment.md` 记录并对齐，本节只列要点与新发现。

### 4.1 优化器选择与超参（✅ 已对齐，见 upstream-alignment.md）

- auto 规则：`iterations = ceil(n/max(batch,nbs))*epochs`，`>10000` → MuSGD（lr0=.01, momentum=.9），否则 AdamW + `lr_fit=round(0.002*5/(4+nc),6)`（`trainer.py:334-347,1211+`；`engine.hpp:142-146,164-168`）。✅
- MuSGD head boost ×3（cv3/one2one_cv3/proto，`engine.hpp:148-156`）、muon 适用 ndim∈{2,4}、混合比 0.2/1.0（`optim.hpp:70,84`）。✅
- wd 缩放 `*= batch*accumulate/nbs`（`trainer.py:330`；`engine.hpp:161`）。✅ accumulate 上限 `nb*epochs`（`engine.hpp:140`）。✅
- momentum：auto 强制 0.9，显式默认 0.937（`default.yaml:98`；`engine.hpp:157-159`）。✅

### 4.2 lr 调度

- ✅ **默认 lr 调度（2026-12-29 已修复）**：上游 `default.yaml:33` 为 `cos_lr: False`，即上游 8.4.264 **默认线性衰减**（`trainer.py` `_setup_scheduler`：`max(1-x/epochs,0)*(1-lrf)+lrf`）。本地原默认 `cos_lr=True`（余弦 one_cycle），与上游默认不符；`upstream-alignment.md` 第 21 行的「一致」记录亦有误。**修复**：`engine.hpp` 中 `cos_lr` 默认改为 **False**（对齐上游），线性路径分母由 `epochs-1` 对齐为 `epochs`（`max(1-ep/epochs,0)`，与上游同式，终点略高于 `lr0*lrf`）；余弦路径与 `loss.ratio` 不受影响。冒烟验证（`runs/align-fix1/train`，1 epoch 不传 `cos_lr`）训练+验证正常。余弦路径复核：公式形状与上游 `one_cycle` 一致（`lrf+(1-lrf)*0.5*(1+cos(π·phase))`），残留微小差异为本地相位分母 `epochs-1`（终点恰达 `lrf`）vs 上游 `epochs`（终点略高于 `lrf`），量级与原线性路径差异相同（微小），未在本次修改范围内改动。
- 🟡 上游 `cos_lr=True` 时经 `LambdaLR` 每 epoch step；本地每 epoch 直接计算。等价。

### 4.3 warmup

上游（`trainer.py:527-543`，`nw=round(min(warmup_epochs,epochs-1)*nb)`，`trainer.py:282-285`）：warmup 期内 accumulate `1→acc0`（interp+round）、**bias 参数组** lr 从 `warmup_bias_lr`(0.1) 降到目标、其余组从 0 升到目标（`default.yaml:102`）、momentum 从 `warmup_momentum`(0.8) 升到目标（`default.yaml:101`）。

本地（`engine.hpp:259-265`）：`wp=min(1, iters/warm)`；momentum `.8→mom` ✅；`effAc=ceil(wp*ac)`（上游 round，±1 窗口，可忽略）；整体 lr 乘 `min(1, iters/warm)` 斜坡，**无 bias 组**（有意差异 #1，alignment 记录）。warmup 上限两边同为 `min(warmup_epochs, epochs-1)*nb`，上游 round、本地截断。🟡 `warmup_momentum`/`warmup_bias_lr` 上游是可配置参数，本地硬编码 0.8 / 无 bias 概念。

### 4.4 梯度累积与损失尺度

- 上游：loss 为 extensity（`×batch_size`，`loss.py:759`）；非 classify 任务 backward **不除** accumulate（`trainer.py:574-575`：`acc = accumulate if task=="classify" else 1`），窗口内梯度直接求和。
- 本地：loss 为 intensive（按正样本 mass 归一，无 ×batch）；梯度预乘 AMP scale（`detection_loss.hpp:168` `mul=scale`），`step(accum)` 统一除 `(scale*accum)`（`optim.hpp:32`）→ 窗口内梯度取**平均**。
- 因此有效梯度比 = `batch×accumulate`（检测族）/ `batch`（classify）。**AdamW/Adam 下 m/√v 对常数缩放不变，更新实际一致**（被吸收）；SGD/MuSGD 的线性分量不具缩放不变性——MuSGD 是大训练（iterations>10000）的自动选择，其 SGD 分量（`optim.hpp:82-84`）有效步幅与上游不同。⚠ 按项目既有决策，`loss*batch_size` 记录为对齐（engine 侧 `report.value*b.n` 补偿，`engine.hpp:244`）；本条为gradient 量级的独立观察，供 MuSGD/SGD 用户知悉。
- 裁剪：上游对 unscale 后的**窗口和**梯度 clip 到 10（`trainer.py:929-933`）；本地对**窗口平均**梯度 clip 到 10（`optim.hpp:53,62`）。阈值语义相差同一 `batch×accumulate` 因子；实际训练中很少触发。🟡
- 报告值：上游 `tloss` = `loss_items`（乘 batch_size **之前**的 intensive 值，`loss.py:759` 返回 dict）的逐批均值；本地 `trainLoss = Σ(value×b.n)/n_images`（`engine.hpp:244,281`）。两者均为 per-image 均值。✅

### 4.5 AMP

- fp16：init_scale 65536、溢出减半并跳过该步、每 2000 成功步 ×2 至上限（`engine.hpp:180,268-276`）≡ GradScaler 默认（`trainer.py:929-935`）。✅（alignment 记录第 20 行）
- 🟡 细节：上游 growth tracker 在遇到 inf 时**清零**；本地 `opt.steps` 只在成功步自增（`optim.hpp:60`），溢出时计数暂停而非清零。影响极小。
- bf16/fp32：scale=1、无溢出路径（`engine.hpp:180,93`）≡ 上游 bf16 autocast 无 scaler。✅

### 4.6 EMA

- 公式 `d=0.9999*(1-exp(-steps/2000))`（`optim.hpp:62` ≡ `torch_utils.py:769-844`）；每个 **optimizer step** 更新一次（上游在 `optimizer_step` 内 `ema.update`，`trainer.py:937-938`；本地融合进 step kernel）。✅
- 覆盖全部 state（含冻结参数与 BN buffers，`optim.hpp:88-89` ≡ 上游 state_dict 全量）。✅
- 🟡 有意差异：本地**用 EMA 权重做验证**（`swapEMA`，`engine.hpp:343-345`）且 `best.safetensors` 仅存 EMA 权重（`engine.hpp:363`）；上游验证用 live 模型、`best.pt` 携带完整训练状态+ema。本地做法与部署产物一致，属改进。

### 4.7 freeze

- ✅ 已修复（2026-12-29）：支持整数 / 逗号列表 / 模块名语法（`engine.hpp:138-181` ≡ 上游 `trainer.py:386-414`）：整数 N 冻结第 0..N-1 层；列表元素拼装为匹配模式 `model.<x>.`——数字元素按层索引前缀匹配（`freeze=0,1` ≡ `freeze=2`），名称元素按子串匹配（如 `23.cv2` 冻结头部 cv2 分支，实测 36 params）。上游始终冻结 `.dfl`，本地网络无独立 DFL 卷积（16 bins 内联于头部 dfl 投影），该项不适用（alignment 有意差异 #2）。补上游「全冻结」报错（`engine.hpp:173-179` ≡ `trainer.py:414-418`）。验证：`freeze=2` 与 `freeze=0,1` grad_norm 逐位一致（57.9314），`freeze=23.cv2` 冻结 36 params 且训练正常完成。
- 冻结参数不参与更新但 EMA 仍跟踪（`optim.hpp:34,65-66,88-89`），效果与上游一致。✅

### 4.8 验证 / early stop / 保存 / resume

- 每 epoch 验证（`val` 默认 true）；patience 默认 100（`default.yaml:14`；`engine.hpp:185`）。✅
- best 判据：本地 `-score`（即最大化 mAP50-95，`engine.hpp:347-350`）≡ 上游 `fitness=w·[P,R,mAP50,mAP50-95], w=[0,0,0,1]`（`metrics.py:1059-1062`）。✅ depth 任务用 val_loss（本地独有任务）。
- early stop：stale 计数等价（`engine.hpp:352-353,376-377,399-400`）。🟡 上游 `possible_stop` 会在真正停止前强制多验证一次以保证 best.pt 新鲜（`trainer.py:672,685`）；本地最后一轮验证已跑过，行为近似等价。
- 保存：`last.ckpt` 每轮、`best.safetensors` 仅改进时、`epoch{N}.ckpt` 按 `save_period`（`engine.hpp:359-366`）。🟡 上游 best.pt 含完整状态（optimizer/scaler/ema/args/metrics/git）；本地 best 为 weights-only，ckpt 状态字段较少（`checkpoint.hpp:11-12,50-51`），无 args/metrics 内嵌与版本戳。
- resume：恢复模型/优化器/steps/rng/lossScale，要求优化器种类一致（`engine.hpp:219-224`）；🟡 无上游的参数兼容白名单（`trainer.py:1081-1125`）。
- close_mosaic：`epochs-ep<=10` 关 mosaic（`engine.hpp:278-279`）≡ 上游 `epoch>=epochs-close_mosaic`（`trainer.py:513-516`），默认 10（`default.yaml:34`）。✅
- ✅ NaN 恢复已实现（2026-12-29，`engine.hpp:267-401` ≡ 上游 `trainer.py:1144-1182 _handle_nan_recovery`）：非有限 loss 抛 `NonfiniteLoss`（`loss.hpp:72`），fp32（lossScale==1）下非有限梯度抛同类异常（`optim.hpp:54-56`；fp16 溢出仍照旧跳步，与 GradScaler 语义一致，见 alignment 有意差异 #3）；异常类型 `types.hpp:29-34`（继承 `runtime_error`，兼容既有 catch）。捕获后重载 `last.ckpt`（权重+EMA+优化器 m/v+lossScale+best/stale+rng 重播种，与 resume 同一路径 `checkpoint::load(..., true)`），重试同一 epoch，≤3 次，成功后计数清零。两处有意偏差：(a) 首 epoch——上游仅告警并继续（`trainer.py:1160-1162`），本地 fail-fast 重抛（fp32 无 scaler，继续训练会以 NaN 权重产出垃圾模型）；(b) 3 次重试后仍非有限则抛明确错误。验证（临时注入钩子 `YOLO_NAN_TEST`，提交前已移除）：首 epoch 守卫打印 "cannot recover ... (first epoch)" 且 exit 1；epoch 2 注入 → "attempt 1/3, retrying from last.ckpt" → steps 恢复为 2 → 训练完成 exit 0；regression detect smoke 逐位一致（0.398069/0.308295/70.7803）。
- 🟡 OOM 自动减半 batch（`trainer.py:576-611`）与 `final_eval`（训练后重验证 best，`trainer.py:1061-1079`）未实现，有意偏差：减半会静默改变 batch 及联动的 lr/wd 缩放语义（本地 OOM 直接以 HIP 错误报出，更易定位）；本地 `best.safetensors` 在改进的那次验证后立即保存（EMA 验证），权重即最佳验证时权重，重验证不改变产物。

### 4.9 上游独有 / 本地独有特性

上游有而本地无（多为基础设施，非算法）：DDP/多卡、`torch.compile`、AutoBatch(`batch=-1`)、按 `time` 训练、`rect`/`multi_scale`、`cache`(ram/disk)、`deterministic`、`channels_last`、class weights(`cls_pw`)、蒸馏、QAT、`single_cls`、plots/callbacks/profiling。
本地独有：depth 任务（`dlog/dgrad/dlam`）、`accumulate`/`clip` 显式 CLI、`results.csv` 附加列（grad_norm/positives/seconds/used_MiB）、`args.yaml`/`resume.yaml` 运行清单、HIP 原生 packed fp16/bf16 GEMM（替代 autocast）。

---

## 5. 数据加载与增强

上游：`ultralytics/data/augment.py`、`dataset.py`、`cfg/default.yaml`；本地：`src/data/data.hpp`。

### 5.1 增强超参默认值

| 参数 | 上游默认 | 本地默认 | 状态 |
| --- | --- | --- | --- |
| hsv_h / hsv_s / hsv_v | .015 / .7 / .4（`default.yaml:117-119`） | 同（`data.hpp:41`） | ✅ |
| fliplr | 0.5（`default.yaml:126`） | 0.5（`data.hpp:41`） | ✅ |
| mosaic | 1.0（`default.yaml:128`） | `data.hpp:41` 为 0，但 engine 以 `a.real("mosaic", 1)` 覆盖（`engine.hpp:53`）→ 有效默认 1.0 | ✅ |
| mixup | 0.0（`default.yaml:129`） | 同（`engine.hpp:52` 覆盖为 0） | ✅ |
| close_mosaic | 10（`default.yaml:34`） | 硬编码 10（`engine.hpp:224-225`） | ✅（见 §4.8） |

### 5.2 Mosaic

- 🟡 **布局：固定 2×2 象限 vs 随机中心**
  - 上游 `Mosaic`（`augment.py:477,514-533,601,614`）：画布 2×imgsz，中心 `yc,xc = uniform(-x, 2s+x)`（`border=(-imgsz//2,-imgsz//2)`），主图可部分出界，最后裁回 imgsz（`augment.py:614`）→ 主图尺度/位置每样本随机。
  - 本地（`data.hpp:244-247`）：4 象限固定在 `(S/2)` 偏移，每图独立 letterbox 进 `S/2` 象限，无裁切、无随机中心。
  - 影响：本地图象限内恒为完整缩略图；上游主图常跨象限被裁，目标尺度分布更多样。均为 2×2、p=mosaic、填充 114，核心结构一致。
- 🟡 **选图**：上游主图=当前样本、其余 `random.choices(buffer)` 或全库随机（`augment.py:496-499`）；本地主图=顺序位置 `pos+b`、其余 `rng()%list.size()`（`data.hpp:246`）。等价（本地无 buffer 概念）。

### 5.3 MixUp

- 🟡 **混合系数**：上游 `np.random.beta(32,32)`（`augment.py:791`，集中在 0.5 附近但非恒定）；本地固定 `cv::addWeighted(im,.5,second,.5,0,im)`（`data.hpp:250-253`）。分布不同但期望一致；mixup 默认关闭，影响小。
- 🟡 上游 MixUp 带 `pre_transform`（对第二图重新跑 mosaic+affine）且语义任务保留高权重图的 mask；本地第二图仅做单次 `sample`。默认关闭，影响小。

### 5.4 几何 / 其他增强缺失

- ✅ **RandomPerspective 已实现（2026-12-29）**：原 🔴「本地仅等比缩放 + 居中、无平移/缩放增益」为真实 gap。现已在 `data.hpp sample()` 内按上游 `_compute_affine_matrix`（augment.py:1092 附近）实现 `M = T @ Sh @ R @ P @ C`：C 以 region 中心（side/2）为原点；P(2,0/1)=U(-perspective,perspective)；R 取 `cv::getRotationMatrix2D((0,0), U(-degrees,degrees), s)`，s=U(1-scale,1+scale)（scale 仅 float 形式，上游 tuple 形式未支持——已注释）；Sh(0,1)/Sh(1,0)=tan(U(-shear,shear)·π/180)；T=U(0.5-translate,0.5+translate)·side。`perspective≠0` 走 `warpPerspective`，否则 `warpAffine(M[:2])`，border=114，与上游一致。新超参 `degrees=0, translate=.1, scale=.5, shear=0, perspective=0` 取上游 default.yaml 值（translate/scale 默认开启即本次修复的核心），经 engine.hpp 接线、cli.hpp 白名单放行。标签同步变换：polygon 逐点、detect/pose 框四角 → AABB、pose 关键点均过 M（齐次坐标，w 归一）；semantic/depth 稠密目标用同一 M 以 INTER_NEAREST  warp 保持对齐。**RNG 纪律**：仿射参数仅在任一参数非零时采样，全零时不消耗 RNG、与旧管线逐位一致（验证见下）。**有意偏差**：(a) mosaic 下上游对 2S×2S 全局画布做一次仿射再中心裁剪，本地对每个象限独立仿射（掩码栅格化/owner 缓冲绑定每图坐标，全局重构风险大于收益；非 mosaic 路径 region=整幅 S×S，与上游逐位同构）；(b) 镜像先于仿射（上游先仿射后翻转），因全部仿射分布为对称 U(-d,d)，镜像共轭后分布等价；(c) 未实现上游 `box_candidates` 过滤/裁剪——本地 TAL+loss 容忍小框/出界框，与既有 letterbox 行为一致。
- ✅ **flipud 已实现**：`sample()` 内 `flipv`（垂直镜像，`cv::flip(im,im,0)`），Y lambda 镜像、semantic/depth mask 同步翻转（mirror+flipv 同开时 flip code=-1）、pose flip_idx 重映射条件扩为 `(mirror||flipv)`；pose 无 flip_idx 时 fliplr/flipud 均禁用（对齐上游 augment.py:2857-2860 的 warning 逻辑）。默认 `flipud=0`（上游同），且仅 flipud>0 时消耗 RNG。
- ✅ **bgr 已实现**：对齐上游 `Format._format_img`（augment.py:2478）——图像以 BGR 读入、默认翻转为 RGB 输出，以概率 `bgr` 保持 BGR 原样喂给模型；仅训练生效（`aug` 门控，对齐 dataset.py:368 `bgr=hyp.bgr if self.augment else 0`）。默认 `bgr=0`，仅 bgr>0 时消耗 RNG。
- 🟡 **CutMix / CopyPaste 不实现（有意偏差）**：上游默认 cutmix=0.0 / copy_paste=0.0（default.yaml:125,130-132），默认配置下无行为差异。CopyPaste 需要逐实例 polygon 保留与 flip/mixup 粘贴模式，本地为「采样时即栅格化」管线、无对应结构；CutMix 需要跨样本配对与标签权重缩放。cli.hpp 白名单会明确拒绝 `cutmix=`/`copy_paste=` 参数而非静默忽略，用户不会误以为生效。
- **验证（2026-12-29）**：ctest 通过。**精确复现**：detect 冒烟 `translate=0 scale=0`（其余默认 0）→ train_loss=0.398069 / val_loss=0.308295，与 Task 6 基线逐位一致（证明全零时零 RNG 消耗、零开销）。**默认增强（translate/scale 生效，损失预期变化）**：detect 0.398069/0.308295 → 2.64568/0.318968；seg 38.4661/5.49828 → 30.774/5.50606；pose 12.9622/11.8483 → 15.0169/11.852（pose-smoke 无 flip_idx，翻转仍关，差异纯来自仿射）。均无 NaN。**flipud=0.5 bgr=0.5** detect 冒烟正常运行（4.74221/0.313799）。val 路径 `aug=false`，新特性全部关闭，验证不受影响。

### 5.5 HSV

- ✅ **公式等价**：本地上游一致采用「加性 hue + 乘性 s/v」：本地逐像素 `(h + h·180·U(-1,1) + 180) % 180`、`s·(1±hsv_s)`、`v·(1±hsv_v)`（`data.hpp:255-265`）≡ 上游 LUT `(x + r[0]*180) % 180`、`clip(x*(r[1]+1))`、`clip(x*(r[2]+1))`（`augment.py:1462-1467`，8.3.79 后的新公式）。本地为逐像素循环、上游为 LUT，数值一致。
- 🟡 **白色保护缺失**：上游 `lut_sat[0] = 0`（`augment.py:1468`，8.3.79 引入）防止纯白像素被染色；本地无此保护。影响极小（仅 s=0 像素）。

### 5.6 翻转 / 标签格式 / 其他

- ✅ **pose 镜像门控**：本地 `mirror` 要求 `flip_idx` 非空（`data.hpp:127`）≡ 上游无 `flip_idx` 时强制 `fliplr=flipud=0`（`augment.py:2857-2861`）。
- ✅ **segment mask 分辨率**：本地 mask 存于 `S/4` 网格、`fillPoly` 光栅化（`data.hpp:210-214`）≡ 上游 `mask_ratio=4`（`augment.py` Format）。
- 🟡 **classify 强制方形**：本地 `W=H=side`（`data.hpp:134-135`，直接拉伸到方形，无 aspect 保持）；上游 classify 训练用 `RandomResizedCrop` + aspect 保持 + `auto_augment`/`erasing`（`default.yaml:133-134`）。本地无 auto_augment/erasing/randaugment。
- 🟡 **letterbox 细节**：本地上游均为中心放置 + 114 填充；上游 rect 模式有 stride 对齐 padding（`augment.py:1747`），本地无 rect（见 §4.9）。
- ✅ **semantic/depth 稠密目标**：本地 `label_mapping` LUT（默认 255，`data.hpp:79-86`）与 `depth_scale`（默认 1000，`data.hpp:78,157`）≡ 上游 semantic/depth Format 的对应处理。

---

## 6. 指标、NMS 与验证

上游：`ultralytics/utils/metrics.py`、各任务 `val.py`；本地：`src/train/metrics.hpp`（共 227 行）。

### 6.1 NMS 与候选筛选

- ✅ **conf 阈值**：本地 `.001`（`metrics.hpp:150`）≡ 上游 val 默认 `conf=0.001`（`default.yaml:55`）。
- ✅ **IoU 阈值**：本地 `.7`（`metrics.hpp:158`）≡ 上游 val 默认 `iou=0.7`（`default.yaml:56`）。
- ✅ **每图上限**：本地 300（`metrics.hpp:155`）≡ 上游 `max_det=300`（`default.yaml:57`）。
- ✅ **按类 NMS**：本地仅与同类 kept 框比较（`k.cls == d.cls`，`metrics.hpp:158`）≡ 上游按类偏移的 NMS；旋转框用 ProbIoU（`metrics.hpp:158` `probiou`）≡ 上游 obb val 的 ProbIoU NMS。
- 🟡 **obb val conf**：上游对 obb 任务强制 `conf=0.01` 以省显存（`validator.py:156`）；本地恒为 `.001`。仅影响 obb 验证的候选集（本地候选略多、显存/耗时略高），对指标影响极小。

### 6.2 预测-GT 匹配

- ✅ **置信度优先贪心**：本地候选按 conf 降序（`metrics.hpp:153`），逐框对同类 GT 算 overlap，再按 10 个 IoU 阈值从低到高为每个 GT 找最高分未占用匹配（`metrics.hpp:212-222`）≡ 上游 `_match_iou`（`metrics.py:96-113`：按 conf 排序、逐预测取最优未占用 GT）。结构与顺序一致。
- ✅ **10 个 IoU 阈值**：本地 `.50 + .05k`（`metrics.hpp:215`）≡ 上游 `np.linspace(0.5, 0.95, 10)`（`niou=10`）。
- ✅ **GT 占用位图**：本地 `used[m] & (1<<k)`（`metrics.hpp:215,219`）≡ 上游 per-threshold `tp` 矩阵的贪心占用语义。

### 6.3 AP / mAP 计算

- ✅ **PR 包络**：本地对 precision 数组自右向左取 max（`metrics.hpp:48-49`）≡ 上游 `np.maximum.accumulate(mpre[::-1])`（`compute_ap`）。
- ✅ **101 点采样**：本地 `prec[(j*ngt+99)/100]`（`metrics.hpp:50-51`，j=0..100，即 recall 阈值 j/100 处首个达标 precision）≡ 上游 `_AP_X = np.linspace(0,1,101)` + `searchsorted` 首达语义（`metrics.py` `compute_ap`）。两者均对 101 个 recall 阈值取均值。
- ✅ **归一化分母**：本地 `/1010.`（`metrics.hpp:51`，101 阈值 × 10 IoU）≡ 上游 `mpre[...].mean()` 对 (10 IoU × nc) 维度取均值（`ap_per_class`）。
- ✅ **`ap_per_class` 分母**：本地 `acc/uni[c]` 仅统计有 GT 的类（`metrics.hpp:26-32`，`n` 计数）≡ 上游 `nt = np.unique(target_cls, return_counts=True)` 只含有标签类。
- ✅ **稳定排序按类分组**：本地 `stable_sort` 按 conf 降序（`metrics.hpp:38`）≡ 上游 `np.argsort(pred_cls, kind="stable")` 后类内按 conf 排序（`ap_per_class`，`metrics.py:895-900`）。
- 🟡 **1000 点曲线仅用于绘图**：上游 `ap_per_class` 另生成 1000 点 p/r/f1 曲线（`metrics.py:889-892` `x = np.linspace(0,1,1000)`）用于 PR/F1 图与 best-of-all-classes 曲线；本地无曲线输出。AP 数值本身不受影响（数值路径均为 101 点）。

### 6.4 fitness / best 判据

- ✅ **检测 fitness**：上游 `DetMetrics.fitness` 权重 `w=[0,0,0,1]`，即仅 mAP50-95（`metrics.py:1059-1062`）≡ 本地 `-score`（`engine.hpp:291-292`，score 为 mAP50-95 循环结果）。判据一致。
- 🟡 **pose fitness 构成**：上游 `PoseMetrics` 继承 `DetMetrics.fitness`，对 `_ap_fields` 逐项求和 = **box mAP50-95 + pose(OKS) mAP50-95**（`metrics.py` `DetMetrics.fitness`：`sum(metric.fitness() for ...)`）；本地 `score()` 对 pose 任务只输出**单一 OKS-based mAP50-95**（`metrics.hpp` overlap 被 OKS 覆盖，无独立 box AP 项）。best 选择准则不同（上游兼顾 box 与 OKS 两条曲线）。

### 6.5 任务专属指标差异

- ✅ **Pose OKS 面积因子已修复（2026-12-29）**：上游 `area = xyxy2xywh(bboxes)[:, 2:].prod(1) * 0.53`（`pose_val.py:145`，0.53 来自 xtcocoapi）；本地验证指标分母已改为 `0.53f * o.w * o.h`（`metrics.hpp` OKS 累加处，附来源注释）。修复后 pose smoke 验证 OKS_mAP50-95 由 0.90099 降至 0.612871（合成数据集 150 epoch 确定性配置），降幅与分母收紧 ~1.9 倍（1/0.53）的预期一致。
- ✅ **OKS sigma**：本地 17 点 COCO sigma 表 + 非 17 点时 `1/nk` 均分（`metrics.hpp:179-184`）≡ 上游 `OKS_SIGMA` / `np.ones(nkpt)/nkpt`（`pose_val.py:73-78`）。
- ✅ **隐藏关键点门控**：本地仅统计 `o.pts[3k+2] > 0` 的 GT 关键点（`metrics.hpp:182`）≡ 上游 `kpt_mask = kpt1[..., 2] != 0`（`metrics.py:270`）。
- 🟡 **全隐藏框回退**：上游对「GT 关键点全部不可见」的框用 `bboxes` 展开回退（`metrics.py:271-276`、`pose_val.py:171-176`）——但该路径仅在 **COCO 导出**（`_coco_task_overlap`）使用，主验证路径 `_process_batch` 不传 `bboxes`；本地无此需求，主路径行为实际一致。
- ✅ **Seg 指标评估范围已核实并精确对齐上游（2026-12-29 复核：原 🔴「本地仅框内统计、seg mAP 系统性偏低」为误读）**：重读上游 b068cee `ops.py`/`segment/val.py` 后确认——上游 `process_mask`/`process_mask_native` 对**预测**掩码执行 `crop_mask`（框外像素置 0），GT 掩码**不裁剪**，随后 `mask_iou(pred_cropped, gt_full)`。因此上游的真实语义是「**框内 pred vs 全图 GT**：交集只可能落在框内，框外 GT 像素计入并集记 FN」，并非「全图无门控」。旧本地实现（cell-center 框门控）实际上已逼近该语义；本次任务一度改成的「全图无门控」反而**偏离**上游（框外 pred 激活会越过框计 TP）。现已回改为**精确复刻上游**（`metrics.hpp` seg 分支）：交集仅在 `crop_mask` 后的框内 pred 像素上累加（`truth && pred && inside`），并集仍覆盖全图（`truth || pred`，框外 GT 记 FN），cell-center 判定沿用旧门控的 `4*(r%a.w)` 坐标系（S/4 网格，+2 取格心）。验证：seg-smoke（`datasets/seg-smoke/`，1 epoch/imgsz=64/batch=2，`runs/align-fix4b`）`train_loss=41.9086`、`val_loss=5.98308`、`mask_mAP50-95=0` 与修复前完全一致（smoke 数据过小，AP 恒为 0，无法区分三种路径），ctest 通过，无退化。
  - **阈值语义**：上游 `process_mask` 对 crop 后掩码 `gt_(0.0)`、`process_mask_native` 用 `torch.gt(c, 0)`（`ops.py`），即 `> 0` 且**无 sigmoid**（proto 系数加权后直接二值化）；本地 `v > 0` 与之等价，保持不变（已在代码注释中说明）。
  - **GT 侧**：上游 segment `val.py:_prepare_batch` 将 GT 掩码插值到 `imgsz//4` 并 `.gt_(0.5)`，**不裁剪到框**；本地 `data.hpp` 用 `fillPoly` 在 `S/4` 网格光栅化多边形，语义一致。
  - **性能**：每个候选框的全图二值 pred mask 采用**惰性展开**——首次遇到同类 GT 时展开一次（`vector<unsigned char> pm`），后续同类 GT 复用，避免重复 proto×系数 计算；框门控只是在累加时多一个 cell-center 比较，开销可忽略。
- ✅ **Classify fitness 已修复（2026-12-29）**：上游 `ClassifyMetrics.fitness = (top1 + top5) / 2`（`metrics.py:1424-1473`：`acc = stack((correct[:,0], correct.max(1).values))`；`val.py:91-92`：`n5 = min(preds.shape[1], len(names), 5)` 取前 k 个索引），单标签分类以该 fitness 作为 best 判据；本地原仅 top1。现 `metrics.hpp`：新增 `sum5`，classify 分支对每样本在 C 类 logits 上统计 target 是否落入前 k（k = min(5, nc)，稳定排序、并列按类索引序，与上游 topk 顺序一致）；`score()` 改为 `(sum + sum5) / (2.0 * max(1., count))`；`engine.hpp:302` fitness = -score 随之自动对齐。显示与 CSV：`label()` 由 `"top1"` 改为 `"top1top5avg"`（仅 classify 受影响，其他任务输出不变）；results CSV 的 val 列（`engine.hpp:329`）现记录该均值而非纯 top1。验证：cls-smoke（`datasets/cls-smoke/`，8 类 × 4 train + 2 val，imgsz=64/1 epoch，`runs/task9/train`）`val_loss=2.08465 top1top5avg=0.375` 无 NaN；detect 回归（`runs/task9/reg`，translate=0 scale=0）train_loss=0.398069 / val_loss=0.308295 与修复前逐位一致，ctest 通过。best 判据对齐经代码阅读确认（1 epoch smoke 无法触发改进路径）。
- 🟡 **Depth 指标集**：上游 `DepthMetrics` 输出 delta1-3 / abs_rel / rmse / silog，fitness = delta1；本地仅 RMSE（`score()` 返回 RMSE）。本地 depth 为自有任务（dlog/dgrad/dlam 损失），指标集为简化实现。
- ✅ **Semantic fitness**：上游 `miou`（仅统计有 GT 的类）≡ 本地 `score()` 的 mIoU-over-present-classes（`metrics.hpp:26-33`）。

### 6.6 验证输出物（上游有、本地无）

- 🟡 混淆矩阵（`ConfusionMatrix`，各任务 val 均累积）：本地无。
- 🟡 PR / F1 / P / R 曲线与图表（`plots=True` 默认开启，`default.yaml:59`）：本地无曲线、无图片输出。
- 🟡 COCO `predictions.json` / `save_json` 导出（`default.yaml:54`）：本地无。
- 🟡 逐样本 speed 计时（preprocess/inference/postprocess 分桶）：本地无。
- 说明：以上均为**报告/导出类产物**，不参与训练循环与 best 判据，对收敛无影响；属产品化范围差异（与 `upstream-alignment.md` 的「单卡/HIP 简化」定位一致）。

---

## 7. 汇总

按标记所在行统计（含表格状态列，约数）：

| 类别 | 数量 | 说明 |
| --- | --- | --- |
| ✅ 已对齐 | ~59 | 数值与行为一致（含 CIoU、TAL 参数、AP 包络、匹配顺序、fitness 权重、EMA、warmup、HSV 等） |
| 🟡 有意差异 | ~33 | 等价替换、仅影响报告/导出产物、或影响可忽略（DFL π/2 折叠、HSV 白保护、pose fitness 构成、验证输出物缺失等） |
| 🔴 尚未对齐 | ~15 | 可能影响收敛/指标（见下方优先修复建议） |

### 优先修复建议（🔴 项，按影响排序）

1. ✅ **已修复（2026-12-29，见 §4.2）** **§4.2 默认 lr 调度**：上游 8.4.264 `default.yaml:33` 为 `cos_lr: False`（默认**线性**衰减），本地默认**余弦** one_cycle——默认训练日程不一致，直接影响所有未显式指定 `cos_lr` 的训练。⚠️ `upstream-alignment.md` 第 21 行称「`cos_lr` 默认 True、两者一致」，与 b068cee 不符，**需复核修正该记录**。
2. ✅ **已核实无需修改（2026-12-29，见 §1.2）** **§1.2 TAL 候选选择**：经重读上游 `tal.py`（b068cee）确认原描述为误读——`count==1` 不是跨 GT 去重，而是丢弃无有效候选的 GT 行（无效 GT 的 topk 索引被填 0 导致计数=topk）；跨 GT 冲突由 `select_highest_overlaps` 按最大 IoU 解决，与本地 match 循环一致；「框内候选排序」与「全局 topk 再 AND 框内 mask」在零 metric 平局之外语义等价。**本地实现无需修改**（已补注释）。
3. ✅ **已修复（2026-12-29，见 §1.4/§6.5）** **§6.5 / §1.4 Pose OKS 面积因子**：assigner（`tal.py:449`）与 metrics（`pose_val.py:145`）两处上游均用 `box_area × 0.53`，本地两处均改为 `0.53 * w*h`（`detection_loss.hpp` / `metrics.hpp`）；损失侧保持原始面积不变（与上游 `KeypointLoss` 一致）。pose smoke 验证 OKS_mAP50-95 0.90099 → 0.612871，降幅符合预期。
4. ✅ **已核实为误读并回改为精确对齐上游（2026-12-29，见 §6.5）** **§6.5 Seg 指标评估范围**：重读上游 b068cee `ops.py`/`segment/val.py` 确认原描述为误读——上游对预测掩码 `crop_mask`（框外置 0）、GT 不裁剪，真实语义是「框内 pred vs 全图 GT（框外 GT 记 FN）」，并非全图无门控。旧本地框门控已逼近该语义；任务 4 一度改成的全图无门控反而偏离上游。现已回改为精确复刻上游（`metrics.hpp` seg 分支）：交集仅在框内 pred 像素累加、并集覆盖全图。seg-smoke 验证 train/val loss 与 `mask_mAP50-95=0` 与修复前完全一致，ctest 通过，无退化。
5. ✅ **已修复（2026-12-29，见 §1.4）** **§1.4 level_range 门控**：`detection_loss.hpp` pose 分支改为两遍门控（`anyGated` 预扫描 + 空回退），最细/最粗 stride 由网格导出（不硬编码 8/32），精确对齐上游 `select_candidates_in_gts`。标准 8/16/32 金字塔下与旧条件逻辑等价，pose smoke train/val loss 与修复前逐位一致、ctest 通过。
6. ✅ **已修复（2026-12-29，见 §1.3）** **§1.3 widen_thin_boxes**：上游按细长程度动态 widen，本地固定阈值——已对齐（stride 列表由网格导出、`reach = R>1 ? 2*(R-1) : 30`、逐 GT stride 提升、仅框内测试加宽，IoU 保持原框）。
7. ✅ **已修复（2026-12-29，见 §3.2）** **§3.2 Seg 损失聚合**：聚合分母不同，缺 `overlap_mask` 与语义分支——crop_mask 门控边界与 marea 归一已对齐（`gain·S²/H`），overlap_mask 以 `Batch.owner` 索引缓冲实现（面积降序栅格化，最小覆盖实例拥有像素）；语义分支 N/A（本地无语义头）。
8. ✅ **已修复（2026-12-29，见 §5.4）** **§5.4 增强缺失**：RandomPerspective（translate=0.1/scale=0.5 默认开启）、flipud、bgr 已实现；CutMix/CopyPaste 为有意偏差（上游默认 p=0，CLI 白名单明确拒绝）。
9. ✅ **已修复（2026-12-29，见 §6.5）** **§6.5 Classify fitness**：本地 `score()` 改为 `(top1+top5)/2`（k=min(5,nc)，`metrics.hpp` 新增 `sum5` 与 top-k 统计），`label()`/CSV 改为记录该均值（`top1top5avg`）；cls-smoke 验证无 NaN，detect 回归逐位一致。
10. ✅ **已修复（2026-12-29，见 §4.7/§4.8）** **§4.7 freeze 语法 + §4.8 NaN 恢复**：freeze 支持整数/列表/模块名语法（`engine.hpp:138-181`；`freeze=0,1` ≡ `freeze=2` 逐位一致，`23.cv2` 冻结 36 params，全冻结报错对齐上游）；非有限 loss/梯度抛 `NonfiniteLoss`（`types.hpp`/`loss.hpp`/`optim.hpp`），trainer 重载 `last.ckpt`（权重+EMA+优化器+rng）重试同一 epoch ≤3 次（≡ 上游 `_handle_nan_recovery`，`trainer.py:1144-1182`）。首 epoch fail-fast（上游仅告警继续）为有意偏差；OOM 减半与 `final_eval` 未实现（有意偏差，理由见 §4.8）。注入钩子验证恢复路径 + regression detect smoke 逐位一致（0.398069/0.308295/70.7803）。

### 备注

- OBB 角度归一化**已确认对齐**（§1.6/§3.3：本地标签侧 `[0, π/2)` 规范 ≡ 上游 `xyxyxyxy2xywhr`；`sin²(2Δθ)` ≡ `calculate_angle_loss`）。此前「归一化缺失」的结论已撤销；唯一残留为 🟡 DFL 目标 π/2 折叠（`loss.py:242-246`），因角度损失与 ProbIoU 天然 π/2 周期，影响有限。
- `return loss * batch_size`（§2.4）为上游长期行为，本地经 engine 侧 `report.value * b.n` 补偿，记为已对齐，非 bug。
- 本报告与 `upstream-alignment.md` 互补：后者记录优化器/warmup/EMA 等已核对一致的条目；本报告聚焦算法差异。两者冲突处以本报告（逐行核对 b068cee 源码）为准，并需回改 `upstream-alignment.md` 第 21 行。
