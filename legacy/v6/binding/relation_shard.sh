#!/usr/bin/env bash
# Run one finite contiguous subset of a registered methods group.
set -euo pipefail
size=$1 board=$2 key=$3 start=$4 end=$5
case "$size-$board" in [48]-[4567]) ;; *) exit 2 ;; esac
case "$key" in B-H|B-M|nat-H|nat-M) ;; *) exit 2 ;; esac
[[ "$start" =~ ^[0-9]+$ && "$end" =~ ^[0-9]+$ ]]
case "${key#*-}" in
    H) methods=(carry overlap bridge repeat-bridge) ;;
    M) methods=(match nearest rotate cue cue-rotate) ;;
esac
source binding/job.sh "$size"
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) $size board $board pid $$ $key $start:$end"
"$PY" -m binding.retention_lock verify
exec "$PY" -u -m binding.relation_run "$size" "${key%-*}" --methods "${methods[@]}" --start "$start" --stop "$end"
