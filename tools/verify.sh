#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exe="${YOLO_BIN:-$PWD/bin/yolo}"
dest="${1:-runs/verify}"
mkdir -p "$dest"
fail=0
run_model() {
    local id="$1" task="$2" data="$3" size=640
    if [[ "$task" == classify ]]; then size=224; fi
    echo "== $id $task $data =="
    if "$exe" "$task" train model="weights/$id.pt" data="$data" device=0 epochs=1 batch=2 imgsz="$size" project="$dest" name="$id" exist_ok=True seed=17 augment=False warmup_epochs=0 lr0=0.0001 nbs=2 > "$dest/$id.log" 2>&1 &&
       [[ -s "$dest/$id/weights/last.ckpt" && -s "$dest/$id/weights/best.safetensors" ]] &&
       awk -F, 'NR==2 && $2>0 && $4>0 && $5>0 && $7>0 && $4+$5+$7<1e12 {pass=1} END{exit !pass}' "$dest/$id/results.csv"; then
         tail -2 "$dest/$id.log"
    else
         tail -10 "$dest/$id.log"
         fail=1
    fi
}
for family in yolov8 yolo11 yolo26; do
    run_model "${family}n" detect coco8.yaml
    run_model "${family}n-seg" segment coco8-seg.yaml
    run_model "${family}n-pose" pose coco8-pose.yaml
    run_model "${family}n-obb" obb dota8.yaml
    run_model "${family}n-cls" classify imagenet10
done
run_model yolo26n-sem semantic cityscapes8.yaml
run_model yolo26n-depth depth depth8.yaml
exit "$fail"
