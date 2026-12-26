#!/usr/bin/env bash
# Download large assets in independently resumable ranges. Never expose a partial archive.
set -euo pipefail
url=$1
dst=$2
n=$3
hash=${4:--}
export url dst n
uniq="$dst.ranges"
mkdir -p "$uniq"
exec 6>"$uniq/lock"
flock -n 6 || exit 1
export uniq size=16777216
piece(){
  local i=$1 a b len f t info code
  a=$((i*size)); b=$((a+size-1))
  if (( b>=n )); then b=$((n-1)); fi
  len=$((b-a+1))
  f=$(printf '%s/%06d.chunk' "$uniq" "$i")
  t="$f.partial"
  if [[ -s "$f" && $(stat -c %s "$f") == "$len" ]]; then return 0; fi
  for delay in 1 3 8 15 30 45 60; do
    if code=$(curl -fLsS --connect-timeout 18 --max-time 600 --speed-limit 8192 --speed-time 90 --range "$a-$b" --max-filesize "$len" -D "$t.header" -w '%{http_code}' "$url" -o "$t") &&
       [[ $code == 206 && $(stat -c %s "$t") == "$len" ]] && grep -Eiq "^content-range: bytes $a-$b/$n[[:space:]]*$" "$t.header"; then
      mv "$t" "$f"; echo "$(date -Is) range $i ok"; return 0
    fi
    sleep "$delay"
  done
  return 1
}
export -f piece
seq 0 $(((n-1)/size)) | xargs -n1 -P4 bash -c 'piece "$1"' --
cat "$uniq"/*.chunk > "$uniq/archive"
[[ $(stat -c %s "$uniq/archive") == "$n" ]]
if [[ "$hash" != '-' ]]; then echo "$hash  $uniq/archive" | sha256sum -c -; fi
unzip -tq "$uniq/archive" >/dev/null
mv "$uniq/archive" "$dst"
echo "$(date -Is) assembled $dst"
