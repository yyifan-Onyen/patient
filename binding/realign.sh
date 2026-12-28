#!/usr/bin/env bash
source binding/job.sh "$1"
b=$1
board=$2
part=$3
shift 3
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board";;
  *) exit 2;;
esac
[[ "$part" == "test" || "$part" == "dev" ]]
echo $$ > "$OUT/alternative-$b-$part-$board.pid"
echo "$(date -u) $b $board $part $*"
exec "$PY" -u -m binding.realign "$part" "$b" "$@"
