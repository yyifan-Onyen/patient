#!/usr/bin/env bash
# Evaluate a fixed family of pronunciation distractors.
source binding/job.sh "$1"
b=$1
board=$2
part=$3
case "$b-$board-$part" in
    [48]-[4567]-dev|[48]-[4567]-test) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
    *) exit 2 ;;
esac
echo $$ > "$OUT/mic-$b-$board-$part.pid"
echo "$(date -u) $*"
"$PY" -u -m binding.mic "$part" "$b"
"$PY" -u -m binding.mic_report "$part" "$b"
echo "$(date -u) completed"
