#!/usr/bin/env bash
# Execute whole chunks of a frozen memo reader on a single assigned card.
source binding/job.sh "$1"
size=$1
board=$2
shift 2
case "$size-$board" in [48]-[4567]) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) $size on $board pid $$ $*"
exec "$PY" -u -m binding.memo_window run --size "$size" "$@"
