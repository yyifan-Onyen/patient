#!/usr/bin/env bash
# Independent frozen-location supplement with no visible CUDA devices.
source binding/job.sh "$1"
b=$1
shift
export CUDA_VISIBLE_DEVICES="" OCD_GPUS="" OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_WAIT_POLICY=PASSIVE
echo "$(date -u) no GPU $b, $*"
exec nice -n 12 "$PY" -u -m binding.locate collect --size "$b" "$@"
