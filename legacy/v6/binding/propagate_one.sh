#!/usr/bin/env bash
# One registered, self-contained training run.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1
echo $$ > "$OUT/positive-$1-$3-$4.pid"
echo "$(date -u) $*"
exec "$PY" -u -m binding.propagate_train "$1" "$3" "$4"
