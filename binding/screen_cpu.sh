#!/usr/bin/env bash
# Matched draft selection on CPU using an explicitly blocked public input set.
source binding/job.sh "$1"
case "$1-$2" in
  4-[01]|8-[012]) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="" OCD_GPUS="" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OMP_WAIT_POLICY=PASSIVE
echo $$ > "$OUT/screen-cpu-$1-$2.pid"
echo "$(date -u) no GPUs, $1 shard $2"
exec nice -n 12 "$PY" -u -m binding.screen_study collect --size "$1" --shard "$2"
