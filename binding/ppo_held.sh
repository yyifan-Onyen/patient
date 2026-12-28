#!/usr/bin/env bash
# A finite block for one size. Full PPO and diagnostics keep separate logs.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0
echo $$ > "$OUT/ppo-held-$b.pid"
for trial in 27 37 47;do
    filename="$OUT/ppo-official-$b-$trial-$(date -u +%s).log"
    echo "$(date -u) training $b $trial $filename"
    if ! bash binding/ppo_batch.sh "$b" "$trial" "$board" > "$filename" 2>&1;then
        echo "$(date -u) NEEDS REVIEW $b $trial"
    fi
done
"$PY" -u -c "from binding.forms import Supplement;from binding.freeze import jobs; e=Supplement($b);[e.run(*r.args('dev','main')) for r,c in jobs($b,'ppo') if c=='main']"
echo "$(date -u) complete"
