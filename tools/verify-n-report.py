#!/usr/bin/env python3
"""Summarize the nano verification queue from saved metrics.

默认读取 10.2.0 回归队列（runs/verify5-rocm-10.2.0，可用环境变量 YOLO_VERIFY_OUT 覆盖），
输出独立报告 reports/verify-n-results-10.2.0.md，不覆盖旧记录 reports/verify-n-results.md，
也不同步 README 表格；显式加 --sync-readme 才同步，且仅允许默认 10.2.0 队列（README 当前
即该队列的正式记录）。--root 指向其他目录时只生成/更新 reports/verify-n-results-<目录名>.md；
两个正式报告只有 --root 为默认队列或显式 --out 指向它们时才允许覆盖。
所有相对路径（--root/--out、7.2.1 对比队列、README 同步目标）均按脚本所在项目根解析，
与调用时 cwd 无关；绝对路径原样使用。
--root 为默认 10.2.0 队列时，自动附上与 7.2.1（runs/verify5）的逐组对比：两代各自读取
自己的基线；仅两代指标名一致、基线为一致的有限数值且最新精度均有效的行计算差值变化，
并按实际数据说明基线是否一致。
任意无效 CSV/日志行只把该行标为数据缺失，不中断整份报告。
旧队列用法：--root runs/verify5 --out reports/verify-n-results.md（旧报告不含 README 表格，勿加 --sync-readme）。
"""
import argparse
import csv
import math
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = "runs/verify5-rocm-10.2.0"
DEFAULT_OUT = "reports/verify-n-results-10.2.0.md"
OLD_ROOT = "runs/verify5"
OLD_OUT = "reports/verify-n-results.md"
# 两个正式报告的规范化绝对路径：默认仅默认队列或显式 --out 才允许覆盖
OFFICIAL = {(PROJECT_ROOT / OLD_OUT).resolve(), (PROJECT_ROOT / DEFAULT_OUT).resolve()}


def norm(p):
    """规范化为项目根下的绝对路径：相对路径按项目根解析，绝对路径原样保留；
    resolve 折叠点段、跟随已有符号链接，已存在组件采用磁盘上的大小写（Windows）。
    正式报告保护判定与实际读写共用此结果，任意 cwd 调用路径语义一致。"""
    path = Path(str(p).replace("\\", "/"))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


parser = argparse.ArgumentParser(description="Summarize the nano verification queue.")
parser.add_argument("--root", default=os.environ.get("YOLO_VERIFY_OUT", DEFAULT_ROOT),
                    help=f"队列输出目录（默认 {DEFAULT_ROOT}，可用环境变量 YOLO_VERIFY_OUT）")
parser.add_argument("--out", default=None,
                    help="输出报告路径（默认目录时为 verify-n-results-10.2.0.md，其他目录时为 verify-n-results-<目录名>.md）")
parser.add_argument("--sync-readme", action="store_true",
                    help="同步 README.md / README.en.md 的 results 表格（默认跳过；仅默认 10.2.0 队列允许）")
args = parser.parse_args()

root = Path(args.root)    # 原始输入：仅用于报告文本引用与默认输出目录名，不用于文件读写
root_norm = norm(root)    # 规范化路径：相对按项目根解析，实际读取与保护判定均用此结果
is_default = root_norm == norm(DEFAULT_ROOT)

# 输出路径同样按项目根规范化：正式报告保护判定与实际写入使用同一结果
if args.out:
    out = norm(args.out)
elif is_default:
    out = norm(DEFAULT_OUT)
else:
    out = norm(Path("reports") / f"verify-n-results-{root.name}.md")
if out in OFFICIAL and not (is_default or args.out):
    print(f"拒绝写入正式报告 {out}：--root 非默认队列时默认输出为 reports/verify-n-results-<目录名>.md；如需写入请显式指定 --out")
    raise SystemExit(1)
# 无效组合先于任何写入拒绝：--sync-readme 仅允许默认 10.2.0 队列
if args.sync_readme and not is_default:
    print(f"拒绝同步 README：--sync-readme 仅允许默认队列 {DEFAULT_ROOT}（当前 --root {root}）")
    raise SystemExit(1)

control = root_norm / "control"
metric_pattern = re.compile(r"^val_loss=\S+\s+([A-Za-z0-9_-]+)=([-+\d.eE]+)", re.M)
tasks = {"detect": "目标检测", "segment": "实例分割", "pose": "姿态估计", "obb": "旋转框检测"}
datasets = {"coco.yaml": "COCO2017", "coco-pose.yaml": "COCO Keypoints", "DOTAv1.yaml": "DOTA v1.0"}


def read_baseline(base_root, name):
    """从指定队列的基线日志取 (指标名, 基线值)；日志缺失/无法解析返回 ("", None)。"""
    basefile = base_root / "baseline" / (name + ".log")
    try:
        text = basefile.read_text(errors="replace")
    except OSError:
        return "", None
    match = metric_pattern.search(text)
    if not match:
        return "", None
    try:
        value = float(match.group(2))
    except ValueError:
        return "", None
    if not math.isfinite(value):
        return "", None
    return match.group(1), value


def read_result(base_root, name):
    """取指定队列 results.csv 最后一行有效轮次：返回 (行数, 行字典或 None)；文件/行无效返回 (0, None)。"""
    result = base_root / name / "results.csv"
    try:
        with result.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("epoch") or "").strip().isdigit()]
    except OSError:
        return 0, None
    if not rows:
        return 0, None
    return len(rows), rows[-1]


def score_of(last_row, metric):
    """从行字典安全取指标值；缺失或非法（含 nan/inf）返回 None。"""
    if not last_row or not metric:
        return None
    try:
        value = float(last_row.get(metric) or "")
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def status_of(name, control, has_evidence):
    if (control / (name + ".stopped")).exists():
        return "本轮后停止"
    if (control / (name + ".skipped")).exists():
        return "手动跳过"
    if (control / (name + ".failed")).exists():
        return "失败"
    if (control / (name + ".done")).exists():
        # 有 .done 标记但基线/最新精度缺失或非法时，无证据判定达标，不得标达标早停
        return "达标早停" if has_evidence else "完成（数据缺失，未判定）"
    if (control / "current").exists() and (control / "current").read_text().split()[:1] == [name]:
        return "进行中"
    return "待验证"


def bar(delta, width=5):
    """差值可视化：每格 1 个百分点，负值实心、正值空心，一眼看出差距大小。"""
    if delta is None:
        return ""
    n = min(width, max(1, int(round(abs(delta)))))
    return "█" * n if delta < 0 else "░" * n


version_tag = "（ROCm 10.2.0）" if is_default else ""
lines = [
    f"# Nano 全量训练验证结果{version_tag}", "",
    f"数据来自 {root} 的基线日志、每轮 results.csv 和队列标记。每组最多 5 轮，达到基线减 3 个百分点后切换。精度均为验证集指标。", "",
    "| 模型 | 任务 | 数据集 | 轮次 | 最新精度 | 基线 | 差值（pp） | 差距 | 状态 |",
    "| --- | --- | --- | ---: | ---: | ---: | ---: | :--- | --- |",
]
counts = {}
plan_entries = (control / "plan").read_text().splitlines()
for entry in plan_entries:
    name, task, data, *_ = entry.split()
    metric, base = read_baseline(root_norm, name)
    epochs, last_row = read_result(root_norm, name)
    score = score_of(last_row, metric)
    has_evidence = metric != "" and base is not None and score is not None
    status = status_of(name, control, has_evidence)
    # 只有实际有限数值满足阈值才标达标；.done 但未达阈值同样纠正
    if status == "达标早停" and (score is None or base is None or score < base - 0.03):
        status = "完成，未达阈值" if (score is not None and base is not None) else "完成（数据缺失，未判定）"
    counts[status] = counts.get(status, 0) + 1

    def pct(v):
        return f"{v * 100:.2f}%" if v is not None else "—"

    delta = (score - base) * 100 if score is not None and base is not None else None
    delta_s = f"{delta:+.2f}" if delta is not None else "—"
    lines.append(f"| {name} | {tasks.get(task, task)} | {datasets.get(data, data)} | {epochs} | {pct(score)} | {pct(base)} | {delta_s} | {bar(delta)} | {status} |")
lines += ["", "## 指标与范围", "",
          "目标检测使用框 mAP50-95，实例分割使用掩码 mAP50-95，姿态使用姿态 mAP50-95，旋转框使用 ProbIoU mAP50-95。差值为最新精度减初始权重基线。「差距」列每格约 1 个百分点：█ 低于基线、░ 高于基线，格数越多差距越大。不同任务的指标不可直接横向比较。",
          "", "手动跳过单独记录。达标早停表示达到本项目设置的基线容差，不能据此认定已复现官方训练精度。基线或最新精度缺失/非法的行标为「完成（数据缺失，未判定）」，不判定达标。待验证和进行中的数据会随训练更新。",
          "", "开发阶段的其他规格和任务验证见 [既有验证记录](README.md)。", "",
          f"更新命令为 `py tools/verify-n-report.py --root {root}`。", ""]

# 单一共享判断：两代指标名一致、两代基线均为有限数值且数值一致、两代最新精度均有效，
# 才认为该行差值变化可直接对比（差值相对各自基线，基线不同则不可比）。
def baseline_comparable(old_metric, old_base, metric, base, old_score, new_score):
    return (old_metric == metric and old_metric != ""
            and old_base is not None and base is not None
            and math.isfinite(old_base) and math.isfinite(base)
            and math.isclose(old_base, base)
            and old_score is not None and new_score is not None)


# 仅默认 10.2.0 队列附带与 7.2.1（runs/verify5）的逐组对比；旧队列目录不存在时跳过
old_root = norm(OLD_ROOT)
if is_default and old_root.is_dir():
    compare = [
        "## 与 7.2.1 基线对比", "",
        "旧数据来自 runs/verify5（ROCm 7.2.1，旧报告 [verify-n-results.md](verify-n-results.md)）。两代各自使用本队列基线日志中的基线值；「差值变化」= 10.2.0 差值 − 7.2.1 差值，差值均相对各自基线；仅当该行两代指标名一致、两代基线为一致的有限数值且两代最新精度均有效时才计算差值变化，否则记为 —。", "",
        "| 模型 | 轮次 | 7.2.1 精度 | 10.2.0 精度 | 7.2.1 差值 | 10.2.0 差值 | 差值变化（pp） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    base_same = True
    compared = 0
    for entry in plan_entries:
        name = entry.split()[0]
        metric, base = read_baseline(root_norm, name)
        epochs, last_row = read_result(root_norm, name)
        new_score = score_of(last_row, metric)
        # 旧队列各读各的基线与指标
        old_metric, old_base = read_baseline(old_root, name)
        old_epochs, old_row = read_result(old_root, name)
        old_score = score_of(old_row, old_metric)
        old_delta = (old_score - old_base) * 100 if old_score is not None and old_base is not None else None
        new_delta = (new_score - base) * 100 if new_score is not None and base is not None else None
        comparable = baseline_comparable(old_metric, old_base, metric, base, old_score, new_score)
        if not (old_base is not None and base is not None and math.isclose(old_base, base)):
            base_same = False
        shift = (new_delta - old_delta) if comparable else None
        if comparable:
            compared += 1
        fmt = lambda v: f"{v * 100:.2f}%" if v is not None else "—"
        fmtd = lambda v: f"{v:+.2f}" if v is not None else "—"
        compare.append(f"| {name} | {old_epochs} → {epochs} | {fmt(old_score)} | {fmt(new_score)} | {fmtd(old_delta)} | {fmtd(new_delta)} | {fmtd(shift)} |")
    base_note = ("两组基线（原始权重 val）完全一致，差值可直接对比。" if base_same
                 else "注意：两代基线不完全一致，「差值变化」仅在基线一致的行计算，其余记为 —，不可直接横比。")
    if compared < len(plan_entries):
        base_note += f"（本表 {len(plan_entries)} 行中 {compared} 行数据完整可比。）"
    compare += ["", base_note, ""]
    lines += compare

lines.insert(3, "状态统计：" + "；".join(f"{k} {v} 组" for k, v in counts.items()) + "。")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print(f"报告已写入 {out}")

# Keep the compact tables in both README languages in sync with the report.
# 仅显式 --sync-readme 且为默认 10.2.0 队列时同步（无效组合已在写入前拒绝）；
# 默认跳过，避免覆盖旧报告关联的 README 表格。
if not args.sync_readme:
    print("已跳过 README 表格同步（默认保护旧记录）；如需同步请加 --sync-readme")
    raise SystemExit(0)
# 无效 --sync-readme 组合已在任何写入之前拒绝（见文件头部检查），此处必为默认队列
translations = {
    "目标检测": "Detection", "实例分割": "Instance segmentation",
    "姿态估计": "Pose", "旋转框检测": "Oriented boxes",
    "本轮后停止": "Stopped after epoch", "手动跳过": "Manually skipped", "达标早停": "Threshold reached",
    "完成，未达阈值": "Finished below threshold", "进行中": "Running",
    "待验证": "Pending", "失败": "Failed", "完成（数据缺失，未判定）": "Finished (missing data)",
    "COCO Keypoints": "COCO Keypoints",
}
for filename, english in (("README.md", False), ("README.en.md", True)):
    path = PROJECT_ROOT / filename  # README 目标显式按项目根解析，与 cwd 无关
    if not path.exists():
        continue
    content = path.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in content or end not in content:
        continue
    table = [
        "| Model | Task | Dataset | Epochs | mAP | Baseline | Δ (pp) | Gap | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | :--- | --- |",
    ] if english else lines[5:7]
    for line in lines[7:]:
        if not line.startswith("| "):
            break
        if english:
            cells = [c.strip() for c in line.strip("|").split("|")]
            cells[1] = translations.get(cells[1], cells[1])
            cells[8] = translations.get(cells[8], cells[8])
            line = "| " + " | ".join(cells) + " |"
        table.append(line)
    before, rest = content.split(start, 1)
    _, after = rest.split(end, 1)
    path.write_text(before + start + "\n\n" + "\n".join(table) + "\n\n" + end + after, encoding="utf-8")
