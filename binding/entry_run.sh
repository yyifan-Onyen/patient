#!/usr/bin/env bash
# One fixed model and physical GPU, exploratory extension, finite history range.
set -euo pipefail
b=$1 board=$2
shift 2
case "$b-$board" in [48]-[4567]) ;; *) exit 2 ;; esac
source binding/job.sh "$b"
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) $b on $board $$ $*"
exec "$PY" -u -m binding.entry_generate "$b" "$@"
