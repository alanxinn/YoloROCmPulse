#!/usr/bin/env bash
# Optional server-side status refresh. Exits once the queue stops.
set -eu
cd "$(dirname "$0")/.."
exec 7>runs/full/control/report.lock
flock -n 7 || exit 0
while :; do
  bash tools/full-status.sh > runs/full/control/report.tmp
  mv runs/full/control/report.tmp runs/full/summary.txt
  if flock -n runs/full/control/queue.lock true; then exit; fi
  sleep 60
done
