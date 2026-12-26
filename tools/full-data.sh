#!/usr/bin/env bash
# Prepare only the original full splits. Never mark an incomplete archive ready.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
control="$root/runs/full/control"
mkdir -p "$control" datasets/downloads
exec 8>"$control/download.lock"
flock -n 8 || exit 0
cd datasets
fetch(){
 local name="$1" bytes="$2" digest="$3" source="$4" f="downloads/$1.zip"
 if [[ $(stat -c %s "$f" 2>/dev/null || echo 0) != "$bytes" ]]; then
   if pgrep -x -a curl | grep -Fq "datasets/$f"; then return 1; fi
   if [[ "$name" == DOTAv1 ]]; then
     bash "$root/tools/full-ranges.sh" "$source/$name.zip" "$f" "$bytes" "$digest" || return 1
   else
   curl -fLsS --connect-timeout 20 --retry 5 --retry-delay 10 --retry-all-errors --speed-limit 8192 --speed-time 120 -C - "$source/$name.zip" -o "$f" || return 1
   fi
 fi
 [[ $(stat -c %s "$f") == "$bytes" ]] || return 1
 if [[ $digest != '-' ]]; then echo "$digest  $f" | sha256sum --check - || return 1; fi
 unzip -tq "$f" >/dev/null || return 1
}
count_images(){ find "$1" -type f \( -iname '*.jpg' -o -iname '*.png' -o -iname '*.jpeg' \) | wc -l; }
check_coco(){
 local dir="$1" nt="$2" nv="$3"
 [[ -s "$dir/train2017.txt" && -s "$dir/val2017.txt" ]] || return 1
 [[ $(awk 'NF{n++}END{print n}' "$dir/train2017.txt") == "$nt" ]] || return 1
 [[ $(awk 'NF{n++}END{print n}' "$dir/val2017.txt") == "$nv" ]] || return 1
 (cd "$dir" && while read -r line || [[ -n $line ]]; do [[ -z "$line" || -s "$line" ]] || exit 1; done < <(cat train2017.txt; echo; cat val2017.txt | sed '/^$/d') )
}
source=https://hf-mirror.com/datasets/pcuenq/coco-2017-mirror/resolve/main
assets=https://github.com/ultralytics/assets/releases/download/v0.0.0
prepare_images(){
 local name="$1" bytes="$2" hash="$3" count="$4"
 [[ ! -f "$control/$name.ok" ]] || return 0
 fetch "$name" "$bytes" "$hash" "$source" || return 1
 mkdir -p coco/images
 unzip -qo "downloads/$name.zip" -d coco/images || return 1
 [[ $(count_images "coco/images/$name") == "$count" ]] || return 1
 touch "$control/$name.ok"
}
prepare_labels(){
 local name="$1" bytes="$2"
 [[ ! -f "$control/$name.ok" ]] || return 0
 fetch "$name" "$bytes" - "$assets" || return 1
 unzip -qo "downloads/$name.zip" || return 1
 touch "$control/$name.ok"
}
nyu(){
 local rootdir=nyu-depth-png f s
 if [[ ! -d "$rootdir/images" ]]; then
   fetch nyu-depth-png 441534962 860b5afa33b86fb74a7b65035338e8d443f10ef04419cd2f435947adbbb0aa7f "$assets" || return 1
   unzip -qo downloads/nyu-depth-png.zip || return 1
 fi
 [[ $(count_images "$rootdir/images/train") == 795 && $(count_images "$rootdir/images/val") == 654 ]] || return 1
 for s in train val; do
   for f in "$rootdir/images/$s"/*.jpg; do
      f=${f##*/}; [[ -s "$rootdir/depth/$s/${f%.jpg}.png" ]] || return 1
   done
 done
 touch "$control/depth.ready"
}
dota(){
 prepare_labels DOTAv1 1988510024 || return 1
 [[ $(count_images DOTAv1/images/train) == 1411 && $(count_images DOTAv1/images/val) == 458 ]] || return 1
 [[ -d DOTAv1/labels/train && -d DOTAv1/labels/val ]] || return 1
 touch "$control/obb.ready"
}
coco(){
 prepare_images val2017 815585330 4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05 5000 || return 1
 prepare_images train2017 19336861798 69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929 118287 || return 1
 if [[ ! -f "$control/pose.ready" ]] && prepare_labels coco2017labels-pose 39493254; then
   for s in train2017 val2017; do
     [[ -L "coco-pose/images/$s" ]] && continue
     if [[ -d "coco-pose/images/$s" ]]; then rmdir "coco-pose/images/$s" || return 1; fi
     ln -s "../../coco/images/$s" "coco-pose/images/$s" || return 1
   done
   if check_coco coco-pose 56599 2346; then touch "$control/pose.ready"; fi
 fi
 if [[ ! -f "$control/detect.ready" ]] && prepare_labels coco2017labels-segments 176694178; then
   if check_coco coco 118287 5000 && [[ -d coco/labels/train2017 && -d coco/labels/val2017 ]]; then
     touch "$control/detect.ready" "$control/segment.ready"
   fi
 fi
}
for pass in {1..600}; do
 if [[ ! -e $control/depth.ready ]]; then nyu || true; fi
 if [[ ! -e $control/pose.ready || ! -e $control/detect.ready ]]; then coco || true; fi
 if [[ ! -e $control/obb.ready ]]; then dota || true; fi
 date -Is
 ls "$control"/*.ready || true
 if [[ -e $control/depth.ready && -e $control/pose.ready && -e $control/detect.ready && -e $control/obb.ready ]]; then exit 0; fi
 sleep 45
done
exit 1
