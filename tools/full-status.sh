#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
root=runs/full
c=$root/control
tmp="$root/status.$$.csv"
echo 'model,task,data,state,batch,imgsz,epoch,max_epochs,patience,metric,baseline,best_epoch,best_score,last_score,train_loss,val_loss,epoch_seconds' >"$tmp"
current=$(awk 'NR==1{print $1}' "$c/current" 2>/dev/null || :)
if [[ ! -e "$c/yolo26n-depth.done" ]] && pgrep -x -a yolo | grep -Fq 'yolo26n-depth'; then current=yolo26n-depth; fi
while read -r id task data image batch; do
    if [[ -s "$c/$id.batch" ]]; then batch=$(cat "$c/$id.batch"); fi
    if [[ -e "$c/$id.done" ]]; then state=finished
    elif [[ -e "$c/$id.failed" ]]; then state=failed
    elif [[ "$id" == "$current" ]]; then state=active
    elif [[ "$task" == semantic || "$task" == classify ]]; then state=hold
    elif [[ ! -e "$c/$task.ready" ]]; then state=preparing_data
    elif [[ ! -s "weights/$id.pt" ]]; then state=preparing_weights
    else state=queued; fi
    base=-
    if [[ -s $root/baseline/$id.log ]]; then
        base=$(awk -F= '/^val_loss=/{v=$NF}END{print v==""?"-":v}' "$root/baseline/$id.log")
    fi
    table=$root/$id/results.csv
    [[ -s $table ]] || table=/dev/null
    awk -F, -v id="$id" -v state="$state" -v batch="$batch" -v task="$task" -v data="$data" -v img="$image" -v base="$base" '
    BEGIN{OFS=",";metric=score=best=bestep=train=val=sec="-";ep=0}
    NR==1 {metric=$6}
    NR>1 && NF>=10 {ep=$1; score=$6; train=$4; val=$5; sec=$9; if(best=="-" || (task=="depth"?score+0<best+0:score+0>best+0)){best=score; bestep=ep}}
    END {print id,task,data,state,batch,img,ep,100,10,metric,base,bestep,best,score,train,val,sec}' "$table" >>"$tmp"
done <"$c/plan"
mv "$tmp" "$root/status.csv"
date -Is
awk -F, 'NR>1{a[$4]++} END {for(s in a)printf "%s=%s ",s,a[s];print ""}' "$root/status.csv"
awk -F, 'NR==1 || $4=="active" || $4=="finished" || $4=="failed"' "$root/status.csv"
if [[ -n "$current" ]]; then
    echo "Latest: $current"
    tail -4 "$root/logs/$current.log" 2>/dev/null || tail -4 "$root/baseline/$current.log" || true
fi

if [[ -x tools/full-view.sh ]]; then bash tools/full-view.sh || echo "report update failed" >&2; fi
