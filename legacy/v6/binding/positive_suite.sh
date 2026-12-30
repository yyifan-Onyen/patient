#!/usr/bin/env bash
# Finite residual batch. Reuse complete runs solely on verified spec and checkpoint.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in
  [48]-[4567]) export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" ;;
  *) exit 2 ;;
esac
export VLLM_USE_V2_MODEL_RUNNER=0
echo $$ > "$OUT/positive-suite-$b-$board.pid"
echo "$(date -u) $*"
function positive_comparison {
  local label=$1
  shift
  local log="$OUT/tr-positive-$b-$label-$(date -u +%s).log"
  echo "$(date -u) $label $* $log"
  if ! "$@" > "$log" 2>&1;then
    echo "$(date -u) NEEDS REVIEW $log"
    return 1
  fi
}
for t in 27 37 47;do
    for a in observed row crossed recall;do
        [[ -s "$OUT/positive-$b-$a-$t/done.json" ]] && continue
        positive_comparison "$a-$t" bash binding/propagate_one.sh "$b" "$board" "$a" "$t" || true
    done
done
positive_comparison dev "$PY" -u -m binding.positive_eval dev "$b"
positive_comparison report-dev "$PY" -u -m binding.positive_eval report "$b" --part dev
positive_comparison test "$PY" -u -m binding.positive_eval test "$b"
positive_comparison report-test "$PY" -u -m binding.positive_eval report "$b" --part test
echo "$(date -u) completed"
