#!/usr/bin/env bash
# One independent reader on one authorized board.
source binding/job.sh "$1"
b=$1
case "$2" in
    [4567]) export CUDA_VISIBLE_DEVICES="$2" OCD_GPUS="$2" ;;
    *) exit 2 ;;
esac
echo "$(date -u) $*"
"$PY" -u -m binding.story_eval run "$b"
"$PY" -u -m binding.story_eval evaluate "$b"
echo "$(date -u) finished $*"
