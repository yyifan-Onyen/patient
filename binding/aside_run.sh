#!/usr/bin/env bash
# Finite sweeps over registered, single-instance cloze prompts.
set -euo pipefail
b=$1
card=$2
part=$3
[[ $# == 3 ]]
case "$b-$card-$part" in [48]-[4567]-dev|[48]-[4567]-new) ;; *) exit 2 ;; esac
source binding/job.sh "$b"
export CUDA_VISIBLE_DEVICES="$card" OCD_GPUS="$card" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) scope $b $card $part PID $$"
"$PY" -m binding.aside_plan verify
if [[ "$part" == new ]]; then
    "$PY" -m binding.aside_plan render
fi
exec "$PY" -u -m binding.aside_engine run --part "$part" --size "$b"
