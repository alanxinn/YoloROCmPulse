#!/usr/bin/env bash
# Only retry missing eligible weights. Keep failed/partial responses out of model paths.
set -eu
cd "$(dirname "$0")/.."
c=runs/full/control
exec 7>"$c/weight-retry.lock"
flock -n 7 || exit 0
fetch_one(){
  local id="$1" dst="weights/$1.pt" temp="weights/$1.pt.retry"
  [[ ! -s $dst ]] || return 0
  if pgrep -xa curl | grep -Fq "weights/$id.pt.part"; then return 0; fi
  if curl --connect-timeout 16 --max-time 3600 --speed-limit 16384 --speed-time 90 --retry-delay 7 --retry 3 --retry-all-errors -fLsS "https://github.com/ultralytics/assets/releases/download/v8.4.0/$id.pt" -o "$temp" && unzip -tq "$temp" >/dev/null; then
     mv -n "$temp" "$dst"; echo "fetched $id"
  else echo "retry later $id"; fi
}
export -f fetch_one
for pass in {1..80}; do
    count=0
    while read -r id task rest; do
        if [[ $task == classify || $task == semantic || -s weights/$id.pt ]]; then continue; fi
        count=$((count+1))
    done < "$c/plan"
    echo "$(date -Is) missing=$count"
    if (( count==0 )); then exit 0; fi
    if ! pgrep -af '^bash runs/full/control/prepare-weights.sh$' >/dev/null; then
       awk '$2!="classify" && $2!="semantic" {print $1}' "$c/plan" | xargs -n1 -P3 bash -c 'fetch_one "$1"' --
    fi
    sleep 180
done
