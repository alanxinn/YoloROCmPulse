#!/usr/bin/env bash
# Alignment check vs upstream ultralytics 8.4.264 (Linux only; needs bin/yolo and datasets).
# Trains a small fixed set of models for a few epochs with pinned seed so local runs can be
# compared against upstream `yolo <task> train` runs with the same arguments.
# Usage: tools/align-upstream.sh          # run all plans
#        tools/align-upstream.sh plan     # only print the plan
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/align
mkdir -p "$out/logs"
# id task data imgsz batch
plan() {
  cat <<'EOF'
yolo11n detect coco.yaml 320 16
yolo11n-seg segment coco.yaml 320 16
yolo11n-pose pose coco-pose.yaml 320 16
yolov8n classify imagenet 128 64
EOF
}
plan > "$out/plan.$$" && mv "$out/plan.$$" "$out/plan"
[[ ${1:-} != plan ]] || exit 0
while read -r id task data image batch; do
  run="$out/$id"
  [[ -s "$run/results.csv" ]] && continue
  echo "== $id $task"
  bin/yolo "$task" train \
    model="weights/$id.pt" project="$out" name="$id" exist_ok=True \
    data="$data" imgsz="$image" device=0 batch="$batch" \
    epochs=3 patience=0 amp=True seed=0 \
    > "$out/logs/$id.log" 2>&1 || { tail -5 "$out/logs/$id.log"; exit 1; }
done < "$out/plan"
echo "done; compare $out/*/results.csv against upstream runs"
