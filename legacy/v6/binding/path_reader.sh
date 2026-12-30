#!/usr/bin/env bash
# Synthetic speaker attribution, separate from the frozen primary grid.
source binding/job.sh "$1"
b=$1
board=$2
shift 2
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
[[ -f "$OUT/path-study/study.json" ]]
echo $$ > "$OUT/path-$b-$board-$(date -u +%s).pid"
echo "$(date -u) $b $board $*"
exec "$PY" -u -m binding.path_reader "$b" "$@"
