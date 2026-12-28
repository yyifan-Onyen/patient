#!/usr/bin/env bash
# Separate three-entry study. Keep the initial, unaltered output study intact.
source binding/job.sh "$1"
case "$1-$2" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$2" OCD_GPUS="$2" ;;
  *) exit 2 ;;
esac
echo $$ > "$OUT/three-values-$1-$2-$$.pid"
echo "$(date -u) $*"
"$PY" -u -m binding.cycle_reader run --size "$1"
"$PY" -u -m binding.cycle_result --size "$1"
echo "$(date -u) finished $*"
