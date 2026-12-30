#!/usr/bin/env bash
# One finite frozen query-key extraction. Use no devices for the CPU pilot.
source binding/job.sh "$1"
b=$1
board=$2
shift 2
case "$board" in
  cpu) export CUDA_VISIBLE_DEVICES="" OCD_GPUS="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
       engine=cpu;;
  [4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board"
          engine=cuda;;
  *) exit 2;;
esac
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_WAIT_POLICY=PASSIVE
echo "$(date -u) $b $board $engine $*"
if [[ "$engine" == cpu ]];then
    exec nice -n 12 "$PY" -u -m binding.qk_read cpu "$b" "$@"
else
    exec "$PY" -u -m binding.qk_read cuda "$b" "$@"
fi
