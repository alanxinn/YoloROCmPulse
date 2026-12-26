#!/usr/bin/env python3
"""Summarize the nano verification queue from saved metrics."""
import csv
import re
from pathlib import Path

root = Path("runs/verify5")
control = root / "control"
metric_pattern = re.compile(r"^val_loss=\S+\s+([A-Za-z0-9_-]+)=([-+\d.eE]+)", re.M)
tasks = {"detect": "目标检测", "segment": "实例分割", "pose": "姿态估计", "obb": "旋转框检测"}
datasets = {"coco.yaml": "COCO2017", "coco-pose.yaml": "COCO Keypoints", "DOTAv1.yaml": "DOTA v1.0"}
lines = [
    "# Nano 全量训练验证结果", "",
    "数据来自 runs/verify5 的基线日志、每轮 results.csv 和队列标记。每组最多 5 轮，达到基线减 3 个百分点后切换。精度均为验证集指标。", "",
    "| 模型 | 任务 | 数据集 | 已完成轮次 | 最新精度 | 初始基线 | 差值（百分点） | 状态 |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
]
counts = {}
for entry in (control / "plan").read_text().splitlines():
    name, task, data, *_ = entry.split()
    basefile = root / "baseline" / (name + ".log")
    match = metric_pattern.search(basefile.read_text(errors="replace")) if basefile.exists() else None
    metric, base = (match.group(1), float(match.group(2))) if match else ("", None)
    result = root / name / "results.csv"
    rows = []
    if result.exists():
        with result.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("epoch") or "").isdigit()]
    score = float(rows[-1][metric]) if rows and metric and rows[-1].get(metric) else None
    if (control / (name + ".stopped")).exists():
        status = "本轮后停止"
    elif (control / (name + ".skipped")).exists():
        status = "手动跳过"
    elif (control / (name + ".failed")).exists():
        status = "失败"
    elif (control / (name + ".done")).exists():
        status = "达标早停" if score is not None and base is not None and score >= base - 0.03 else "完成，未达阈值"
    elif (control / "current").exists() and (control / "current").read_text().split()[:1] == [name]:
        status = "进行中"
    else:
        status = "待验证"
    counts[status] = counts.get(status, 0) + 1
    def pct(v):
        return f"{v * 100:.2f}%" if v is not None else "—"
    delta = f"{(score - base) * 100:+.2f}" if score is not None and base is not None else "—"
    lines.append(f"| {name} | {tasks.get(task, task)} | {datasets.get(data, data)} | {len(rows)} | {pct(score)} | {pct(base)} | {delta} | {status} |")
lines += ["", "## 指标与范围", "",
          "目标检测使用框 mAP50-95，实例分割使用掩码 mAP50-95，姿态使用姿态 mAP50-95，旋转框使用 ProbIoU mAP50-95。差值为最新精度减初始权重基线。不同任务的指标不可直接横向比较。",
          "", "手动跳过单独记录。达标早停表示达到本项目设置的基线容差，不能据此认定已复现官方训练精度。待验证和进行中的数据会随训练更新。",
          "", "开发阶段的其他规格和任务验证见 [既有验证记录](README.md)。", "",
          "更新命令为 `python3 tools/verify-n-report.py`。", ""]
lines.insert(3, "状态统计：" + "，".join(f"{k} {v} 组" for k, v in counts.items()) + "。")
Path("reports/verify-n-results.md").write_text("\n".join(lines), encoding="utf-8")

# Keep the compact tables in both README languages in sync with the report.
translations = {
    "目标检测": "Detection", "实例分割": "Instance segmentation",
    "姿态估计": "Pose", "旋转框检测": "Oriented boxes",
    "本轮后停止": "Stopped after epoch", "手动跳过": "Manually skipped", "达标早停": "Threshold reached",
    "完成，未达阈值": "Finished below threshold", "进行中": "Running",
    "待验证": "Pending", "失败": "Failed",
    "COCO Keypoints": "COCO Keypoints",
}
for filename, english in (("README.md", False), ("README.en.md", True)):
    path = Path(filename)
    if not path.exists():
        continue
    content = path.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in content or end not in content:
        continue
    table = [
        "| Model | Task | Dataset | Epochs | mAP | Baseline | Δ (pp) | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ] if english else lines[5:7]
    for line in lines[7:]:
        if not line.startswith("| "):
            break
        if english:
            cells = [c.strip() for c in line.strip("|").split("|")]
            cells[1] = translations.get(cells[1], cells[1])
            cells[7] = translations.get(cells[7], cells[7])
            line = "| " + " | ".join(cells) + " |"
        table.append(line)
    before, rest = content.split(start, 1)
    _, after = rest.split(end, 1)
    path.write_text(before + start + "\n\n" + "\n".join(table) + "\n\n" + end + after, encoding="utf-8")
