#!/usr/bin/env bash
# Serial, resumable single-GPU training. Readiness requires complete train and val splits.
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/full
ctrl=$out/control
mkdir -p "$ctrl" "$out/logs" "$out/baseline"
declare -A data=( [detect]=coco.yaml [segment]=coco.yaml [pose]=coco-pose.yaml [obb]=DOTAv1.yaml [depth]=nyu-depth.yaml [semantic]=cityscapes.yaml [classify]=imagenet )
declare -A suffix=( [detect]='' [segment]=-seg [pose]=-pose [obb]=-obb [depth]=-depth [semantic]=-sem [classify]=-cls )
make_plan(){
  local size v task image b
  for size in n s m l x; do
    for task in depth obb detect pose segment semantic classify; do
      image=640
      [[ $task == classify ]] && image=224
      case $task in
        depth) batches=(20 18 10 8 6);;
        segment) batches=(24 16 10 8 6);;
        classify) batches=(256 192 128 96 64);;
        semantic) batches=(16 12 8 6 4);;
        *) batches=(32 24 12 10 8);;
      esac
      case $size in n) b=0;; s) b=1;; m) b=2;; l) b=3;; x) b=4;; esac
      for v in v8 11 26; do
        if [[ $v != 26 && ( $task == depth || $task == semantic ) ]]; then continue; fi
        echo "yolo$v$size${suffix[$task]} $task ${data[$task]} $image ${batches[$b]}"
      done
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
     if [[ $epoch =~ ^[0-9]+$ ]] && ((epoch >= 100)); then touch "$ctrl/$id.done"; return 0; fi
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
    bin/yolo "$task" train "${opt[@]}" "${cfg[@]}" epochs=100 patience=10 amp=True optimizer=AdamW lr0="$lr" cos_lr=True warmup_epochs=0.1 augment=False save=True seed=0 2>&1 |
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
    if [[ $task == classify || $task == semantic ]]; then continue; fi
    if [[ -e "$ctrl/$id.done" || -e "$ctrl/$id.failed" ]]; then continue; fi
    if [[ ! -f "$ctrl/$task.ready" || ! -s "weights/$id.pt" ]]; then pending=$((pending+1)); continue; fi
    if ! train "$id" "$task" "$dataset" "$image" "$batch"; then
      stamp "failed $id"; date -Is > "$ctrl/$id.failed"
    fi
    : > "$ctrl/current"
  done < "$ctrl/plan"
  if ((pending==0)); then break; fi
  stamp "$pending inputs pending"
  sleep 90
done
stamp "eligible queue drained; check .failed and the 20 held models"
