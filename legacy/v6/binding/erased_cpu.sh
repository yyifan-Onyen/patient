#!/usr/bin/env bash
# Cache identical value-erased prompts within the same part and display only.
source binding/job.sh "$1"
b=$1
shift
export CUDA_VISIBLE_DEVICES="" OCD_GPUS="" OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "$(date -u) no GPU $b, $*"
exec nice -n 12 "$PY" -u -m binding.erased collect --b "$b" "$@"
