#!/usr/bin/env bash
# Reconstruct shortlisted witness queries on exactly one authorized device.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in
    [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
    *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
echo "$(date -u) size $b card $board pid $$"
exec "$PY" -u -m binding.priority_probe collect "$b"
