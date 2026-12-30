#!/usr/bin/env python3
"""Stop a training process after a saved, validated epoch reaches the baseline tolerance."""
import csv
import math
import re
import subprocess
import sys
import time
from pathlib import Path

task, baseline_file, results_file, separator, *command = sys.argv[1:]
if separator != "--" or not command:
    raise SystemExit("invalid command")
baseline = Path(baseline_file).read_text(encoding="utf-8-sig")
match = re.search(r"^val_loss=\S+\s+([A-Za-z0-9_-]+)=([-+\d.eE]+)", baseline, re.M)
if not match:
    raise SystemExit("missing baseline metric")
metric, reference = match.group(1), float(match.group(2))
if not math.isfinite(reference):
    raise SystemExit("invalid baseline metric")

def reached():
    try:
        with open(results_file, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in reversed(rows):
            if not row.get("epoch") or not row.get(metric):
                continue
            score = float(row[metric])
            if not math.isfinite(score):
                continue
            # For bounded metrics use 3 percentage points. For depth use 3% relative RMSE.
            good = score <= reference * 1.03 if task == "depth" else score >= reference - 0.03
            if good:
                return row["epoch"], score
    except (OSError, ValueError, csv.Error):
        pass
    return None

already = reached()
if already:
    print(f"threshold reached at epoch {already[0]} {metric}={already[1]} baseline={reference}", flush=True)
    raise SystemExit(0)

proc = subprocess.Popen(command)
try:
    while proc.poll() is None:
        result = reached()
        if result:
            print(f"threshold reached at epoch {result[0]} {metric}={result[1]} baseline={reference}; switching model", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise SystemExit(0)
        time.sleep(1)
    raise SystemExit(proc.returncode)
finally:
    if proc.poll() is None:
        proc.terminate()
        proc.wait()
