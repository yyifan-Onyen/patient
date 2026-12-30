#!/usr/bin/env bash
# Single replica. All output paths contain the computation digest.
set -euo pipefail
source binding/job.sh "$1"
size=$1 board=$2
shift 2
case "$board" in [4567]) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) $size board $board pid $$ $*"
"$PY" -m binding.retention_lock verify
for key in "$@"; do
    split=${key%-*}
    case "${key#*-}" in
        H) methods=(carry overlap bridge repeat-bridge) ;;
        M) methods=(match nearest rotate cue cue-rotate) ;;
        *) exit 1 ;;
    esac
    echo "$(date -u) $size $key"
    "$PY" -u -m binding.relation_run "$size" "$split" --methods "${methods[@]}"
    echo "$(date -u) complete $key"
done
