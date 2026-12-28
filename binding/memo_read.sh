#!/usr/bin/env bash
# Scoring frozen responses, always on one owned board.
source binding/job.sh "$1"
size=$1
board=$2
shift 2
case "$size-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board";;
  *) exit 2;;
esac
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "$(date -u) size $size on $board pid $$ $*"
exec "$PY" -u -m binding.memo_study run --size "$size" "$@"
