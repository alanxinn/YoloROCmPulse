#!/usr/bin/env bash
# Serial, resumable single-GPU training. Readiness requires complete train and val splits.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} != plan ]]; then exec >>runs/verify5/logs/queue.log 2>&1; fi
out=runs/verify5
ctrl=$out/control
mkdir -p "$ctrl" "$out/logs" "$out/baseline"
declare -A data=( [detect]=coco.yaml [segment]=coco.yaml [pose]=coco-pose.yaml [obb]=DOTAv1.yaml [depth]=nyu-depth.yaml [semantic]=cityscapes.yaml [classify]=imagenet )
declare -A suffix=( [detect]='' [segment]=-seg [pose]=-pose [obb]=-obb [depth]=-depth [semantic]=-sem [classify]=-cls )
make_plan(){
  local task v
  for task in detect segment pose obb; do
    for v in v8 11 26; do
      case $task in
        detect) echo "yolo${v}n detect coco.yaml 640 32";;
        segment) echo "yolo${v}n-seg segment coco.yaml 640 24";;
        pose) echo "yolo${v}n-pose pose coco-pose.yaml 640 32";;
        obb) echo "yolo${v}n-obb obb DOTAv1.yaml 640 32";;
      esac
    done
  done
}
make_plan > "$ctrl/plan.$$"
mv "$ctrl/plan.$$" "$ctrl/plan"
[[ ${1:-} != plan ]] || exit 0
exec 8>"$ctrl/queue.lock"
flock -n 8 || exit 0
echo $$ > "$ctrl/queue.pid"
stamp(){ echo "$(date -Is) $*"; }
exec 9>"$ctrl/gpu.lock"
stamp "waiting for exclusive GPU"
flock 9
stamp "GPU acquired"
train(){
  local id=$1 task=$2 datafile=$3 image=$4 b=$5
  local log="$out/logs/$id.log" run="$out/$id" ck="$out/$id/weights/last.ckpt"
  local base="$out/baseline/$id.log" rc=0
  local opt=() cfg=() lr=0.00005
  [[ $task == depth ]] && lr=0.00003
  [[ -f "$ctrl/$id.batch" ]] && b=$(cat "$ctrl/$id.batch")
  if [[ -s $run/results.csv ]]; then
     local epoch
     epoch=$(tail -1 "$run/results.csv" | cut -d, -f1)
     if [[ $epoch =~ ^[0-9]+$ ]] && ((epoch >= 5)); then touch "$ctrl/$id.done"; return 0; fi
  fi
  while (( b >= 1 )); do
    echo "$b" > "$ctrl/$id.batch"
    echo "$id $task $b" > "$ctrl/current"
    cfg=(data="$datafile" imgsz="$image" device=0 batch="$b")
    if ! grep -sq '^val_loss=' "$base"; then
      stamp "baseline $id b=$b"
      rc=0
      bin/yolo "$task" val model="weights/$id.pt" "${cfg[@]}" > "$base" 2>&1 || rc=$?
      if ((rc)); then
        if grep -Eiq 'out of memory|hipErrorOutOfMemory|memory allocation|alloc_failed|memory_error' "$base" && ((b>1)); then
          b=$((b/2)); continue
        fi
        tail -4 "$base"; return "$rc"
      fi
    fi
    opt=(model="weights/$id.pt" project="$out" name="$id" exist_ok=True)
    if [[ -s "$ck" ]]; then opt=(model="$ck" resume=True); fi
    stamp "training $id b=$b ${opt[*]}"
    rc=0
    local attempt="$out/logs/$id-attempt.log"
    python3 tools/verify5-threshold.py "$task" "$base" "$run/results.csv" -- bin/yolo "$task" train "${opt[@]}" "${cfg[@]}" epochs=5 patience=0 amp=True optimizer=AdamW lr0="$lr" cos_lr=True warmup_epochs=0.1 augment=False save=True seed=0 2>&1 |
       tee "$attempt" >> "$log" || rc=$?
    if ((rc==0)) && [[ -s "$ck" && -s "$run/weights/best.safetensors" ]]; then
      touch "$ctrl/$id.done"
      stamp "completed $id"
      return 0
    fi
    if grep -Eiq 'out of memory|hipErrorOutOfMemory|memory allocation|alloc_failed|memory_error' "$attempt" && ((b>1)); then
      stamp "OOM $id batch=$b, retry on GPU"
      b=$((b/2))
    else
      tail -5 "$attempt"; return 1
    fi
  done
  return 1
}
while true; do
  pending=0
  while read -r id task dataset image batch; do
    if [[ -e "$ctrl/$id.done" || -e "$ctrl/$id.failed" ]]; then continue; fi
    if [[ ! -f "runs/full/control/$task.ready" || ! -s "weights/$id.pt" ]]; then pending=$((pending+1)); continue; fi
    if ! train "$id" "$task" "$dataset" "$image" "$batch"; then
      stamp "failed $id"; date -Is > "$ctrl/$id.failed"
    fi
    : > "$ctrl/current"
  done < "$ctrl/plan"
  if ((pending==0)); then break; fi
  stamp "$pending inputs pending"
  sleep 90
done
stamp "queue drained; check .failed markers"
