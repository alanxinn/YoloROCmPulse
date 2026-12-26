#!/usr/bin/env bash
# Download the default TASK2DATA fixtures and standard nano checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p datasets weights
base=https://github.com/ultralytics/assets/releases/download
fetch(){
  if [[ ! -s "$2" ]]; then
    curl --retry 3 --proto '=https' --proto-redir '=https' -fLSs "$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
for ds in coco8 coco8-seg coco8-pose dota8 imagenet10 cityscapes8 depth8-png; do
  if [[ ! -d "datasets/$ds" ]]; then
    fetch "$base/v0.0.0/$ds.zip" "datasets/$ds.zip"
    dir=datasets
    if [[ "$ds" == imagenet10 ]]; then dir=datasets/imagenet10; fi
    unzip -qn "datasets/$ds.zip" -d "$dir"
  fi
done
for v in yolov8 yolo11 yolo26; do
  for suffix in '' -seg -pose -obb -cls -sem -depth; do
    if [[ "$v" != yolo26 && ( "$suffix" == -sem || "$suffix" == -depth ) ]]; then continue; fi
    name="${v}n$suffix.pt"
    fetch "$base/v8.4.0/$name" "weights/$name"
  done
done
