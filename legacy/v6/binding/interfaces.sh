#!/usr/bin/env bash
# Launch only after release of the selected GPU. Additional patient
# experiments use an independent runtime and records on patient RAID.
source binding/job.sh "$1"
b=$1
board=$2
case "$b-$board" in
  [48]-[4567]) ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$board" OCD_GPUS="$board" VLLM_USE_V2_MODEL_RUNNER=0
echo $$ > "$OUT/interfaces-$b.pid"
echo "$(date -u) gpu $board"
function patient_format_study {
    local label=$1
    shift
    local f="$OUT/form-$b-$label-$(date -u +%s).log"
    echo "$(date -u) $label $* $f"
    if ! "$PY" -u -m "$@" > "$f" 2>&1; then
       echo "$(date -u) NEEDS REVIEW $label"
    fi
}
patient_format_study collect binding.response_study "$b" collect
for t in 27 37 47;do
   for arm in suggested evidence sft dpo;do
       patient_format_study "$arm-$t" binding.response_study "$b" "$arm" "$t"
   done
   patient_format_study "dev-$t" binding.forms "$b" --conditions main
done
patient_format_study 'dev-forms' binding.forms "$b" --conditions main paraphrase dialogue prose
patient_format_study 'scores' binding.forms "$b" --report --conditions main paraphrase dialogue prose
echo "$(date -u) completed"
