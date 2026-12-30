#!/usr/bin/env bash
# Blocked replications. One vLLM worker or official trainer on a single GPU.
source binding/job.sh "$1"
b=$1
echo $$ > "$OUT/supplement-$b.pid"
previous=$(cat "$OUT/replicate-$b.pid")
while [[ -e /proc/$previous ]]; do sleep 5; done
function run_patient_followup {
    local label=$1
    shift
    local file="$OUT/add-$b-$label.log"
    if [[ -f "$file" ]]; then file="$OUT/add-$b-$label-$(date -u +%s).log"; fi
    echo "$(date -u) $b $label $*"
    if ! "$PY" -u -m "$@" > "$file" 2>&1; then
        echo "$(date -u) NEEDS REVIEW $file"
    fi
}
VLLM_USE_V2_MODEL_RUNNER=0 run_patient_followup dev-core binding.grid "$b" --phase core
for t in 27 37 47;do
    run_patient_followup "support-$t" binding.augment "$b" support "$t"
    for arm in paired shuffle uniform;do
        run_patient_followup "anchored-$arm-$t" binding.augment "$b" "$arm" "$t" --support
        run_patient_followup "low-$arm-$t" binding.augment "$b" "$arm" "$t" --lr 1e-5 --tag low
    done
    for arm in exact uncertain hard twin opportunity decoupled own;do
        run_patient_followup "recall-$arm-$t" binding.augment "$b" "$arm" "$t" --mode recall
    done
    for arm in relative jointnorm;do
        run_patient_followup "branch-$arm-$t" binding.augment "$b" "$arm" "$t"
    done
    if [[ "$b" == 4 ]]; then
        for arm in opportunity decoupled own;do
            run_patient_followup "direct-$arm-$t" binding.augment 4 "$arm" "$t"
            run_patient_followup "secondary8-$arm-$t" binding.augment 8 "$arm" "$t" --secondary
        done
    fi
done
VLLM_USE_V2_MODEL_RUNNER=0 run_patient_followup dev-full binding.grid "$b" --phase full
echo "$(date -u) completed"
