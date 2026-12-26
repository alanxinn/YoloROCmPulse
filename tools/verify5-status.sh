#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
c=runs/verify5/control
f=runs/verify5/logs/queue.log
[[ -f "$c/plan" ]] || { echo 'Queue not started'; exit 1; }
while read -r id task data image batch; do
  if [[ -e "$c/$id.done" ]]; then state=done
  elif [[ -e "$c/$id.failed" ]]; then state=failed
  elif [[ -e "$c/current" ]] && grep -q "^$id " "$c/current"; then state=active
  elif [[ ! -e "runs/full/control/$task.ready" ]]; then state=waiting_data
  elif [[ ! -s "weights/$id.pt" ]]; then state=waiting_weights
  else state=queued; fi
  echo "$state $id"
done < "$c/plan" | awk '{n[$1]++; if($1=="active" || $1=="failed") print} END{for(s in n) print s,n[s]}'
if [[ -e "$c/current" ]]; then
  read -r id rest < "$c/current" || true
  if [[ -n ${id:-} ]]; then
    tail -4 "runs/verify5/logs/$id.log" 2>/dev/null || tail -4 "runs/verify5/baseline/$id.log" 2>/dev/null || true
  fi
fi
tail -4 "$f"
