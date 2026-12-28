#!/usr/bin/env bash
# Additional schedule experiment, only after release of the specified card.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0
echo $$ > "$OUT/direction-$b.pid"
echo "$(date -u) gpu $board"
for t in 27 37 47; do
    for arm in signal signalshuffle; do
        filename="$OUT/run-$b-$arm-$t-$(date -u +%s).log"
        echo "$(date -u) $arm $t $filename"
        if ! "$PY" -u -m binding.direction_train "$b" "$arm" "$t" > "$filename" 2>&1;then
            echo "$(date -u) NEEDS REVIEW $b $arm $t"
        fi
    done
done
"$PY" -u -c "from binding.forms import Supplement;from binding.freeze import jobs; e=Supplement($b);[e.run(*r.args('dev','main')) for r,c in jobs($b,'direction') if c=='main' and r.readable()]"
echo "$(date -u) complete"
