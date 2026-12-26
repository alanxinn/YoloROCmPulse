#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exe="${YOLO_BIN:-$PWD/bin/yolo}"
out="${1:-runs/scales}"
mkdir -p "$out"
fail=0
for size in s m l x; do
  for v in yolov8 yolo11 yolo26; do
    for suffix in '' -seg -pose -obb -cls -sem -depth; do
      if [[ "$v" != yolo26 && ( "$suffix" == -sem || "$suffix" == -depth ) ]]; then continue; fi
      id="$v$size$suffix"
      if "$exe" train model="$id.yaml" imgsz=128 batch=4 epochs=1 device=0 amp=False save=False augment=False project="$out" name="$id" exist_ok=True > "$out/$id.log" 2>&1 &&
          awk -F, 'NR==2 && $2>0 && $4>0 && $5>0 && $7>0 {pass=1} END{exit !pass}' "$out/$id/results.csv"; then
          echo "ok $id"
      else
          echo "FAIL $id"
          tail -4 "$out/$id.log"
          fail=1
      fi
    done
  done
done
exit "$fail"
