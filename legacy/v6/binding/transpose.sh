#!/usr/bin/env bash
# An independent inference-only extension. One physical H100 per process.
source binding/job.sh "$1"
b=$1;board=$2;part=$3;shift 3
case "$b-$board" in
   [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board";;
   *) exit 2;;
esac
case "$part" in
   dev|test) ;;
   *) exit 2;;
esac
echo $$ > "$OUT/transpose-$b-$board-$part.pid"
echo "$(date -u) $b $board $part"
exec "$PY" -u -m binding.transpose "$part" "$b" "$@"
