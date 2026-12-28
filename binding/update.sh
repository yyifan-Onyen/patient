#!/usr/bin/env bash
# Run from the patient directory after the corresponding single-turn cohort.
source binding/job.sh "$1"
b=$1
board=$2
part=$3
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES=$board OCD_GPUS=$board ;;
  *) exit 2 ;;
esac
[[ "$part" == "test" || "$part" == "dev" ]]
export VLLM_USE_V2_MODEL_RUNNER=0
echo $$ > "$OUT/update-$part-$b-$board.pid"
echo "$(date -u) $part $b $board"
"$PY" -u -m binding.update "$part" "$b"
"$PY" -u -m binding.update_report "$part" "$b"
echo "$(date -u) completed"
