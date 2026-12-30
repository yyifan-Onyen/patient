#!/usr/bin/env bash
# Rerun only missing development records using the same CPU configuration.
source binding/job.sh "$1"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" MKL_NUM_THREADS="$2" OMP_NUM_THREADS="$2"
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "$(date -u) $* process $$"
exec "$PY" -u -m binding.relation_run "$1" dev --backend cpu --methods match given
