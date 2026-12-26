#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/verify5/{control,logs,baseline}
nohup bash tools/full-data.sh >>runs/verify5/logs/data.log 2>&1 </dev/null &
nohup bash tools/verify5-extra.sh >>runs/verify5/logs/extra-data.log 2>&1 </dev/null &
nohup bash tools/verify5-weights.sh >>runs/verify5/logs/weights.log 2>&1 </dev/null &
nohup bash tools/verify5-train.sh >>runs/verify5/logs/queue.log 2>&1 </dev/null &
