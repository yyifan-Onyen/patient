#!/usr/bin/env bash
# Run from the patient repo. One fixed physical device, no inherited model state.
set -euo pipefail
umask 077
source scripts/env.sh
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin" CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export R="$OCD_RAID" PY="$OCD_PY" OCD_GPUS=6,7 OUT="$OCD_RAID/runs/bind27"
[[ $(findmnt -n -o TARGET -T "$R") == /raid && -w "$R" && $(realpath "$R") == "$R" ]]
for f in "$PY" "$LD_PRELOAD" "$CUDA_HOME"; do
    path=$(readlink -f "$f")
    [[ "$path/" == "$OCD_RUNTIME_ENV/"* ]]
    echo "$path"
done
case "$1" in
4) export CUDA_VISIBLE_DEVICES=6 ;;
8) export CUDA_VISIBLE_DEVICES=7 ;;
*) exit 2 ;;
esac
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
mkdir -p "$OUT"
export PYTORCH_ALLOC_CONF=expandable_segments:True
