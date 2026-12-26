#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
c=runs/full/control
exec 7>"$c/extra-data.lock"
flock -n 7 || exit 0
while :; do
  for pair in 'classify imagenet' 'semantic cityscapes'; do
    read -r task dataset <<< "$pair"
    [[ -e "$c/$task.ready" ]] && continue
    if python3 tools/verify5-extra.py "$dataset"; then
      touch "$c/$task.ready"
      echo "$(date -Is) ready $task"
    else
      echo "$(date -Is) waiting for authorized $dataset data"
    fi
  done
  [[ -e "$c/classify.ready" && -e "$c/semantic.ready" ]] && exit 0
  sleep 180
done
