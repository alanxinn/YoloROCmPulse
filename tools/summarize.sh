#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports
echo 'model,task,dataset,init,imgsz,precision,train_n,val_n,steps,train_loss,val_loss,metric,score,grad_norm,positives,seconds,device_used_MiB' > reports/verification.csv
for root in runs/verified runs/scales; do
    for file in "$root"/*/results.csv; do
        dir=$(dirname "$file")
        model=$(basename "$dir")
        size=128
        precision=FP32
        init=yaml
        if [[ $root == runs/verified ]]; then
            init=pt
            precision=FP16
            size=640
            if [[ $model == *-cls ]]; then size=224; fi
        fi
        awk -F'[ ,=]+' -v model="$model" -v size="$size" -v pt="$init" -v precision="$precision" '
        NR==FNR { if($2=="train"){data=$1; nt=$3; nv=$5} if($1==model) task=$2; next }
        FNR==1 {metric=$6; next}
        FNR==2 {OFS=","; print model,task,data,pt,size,precision,nt,nv,$2,$4,$5,metric,$6,$7,$8,$9,$10}' "$root/$model.log" "$file" >> reports/verification.csv
    done
done
cp runs/check/{gradient,scales,overfit,verify}.log reports/
wc -l reports/verification.csv
head -4 reports/verification.csv
tail -3 reports/verification.csv
