#!/usr/bin/env bash
# LoRA SFT with the repository's LlamaFactory in the patient-rsi-sft environment: loss-mask audit, training, merge.
# Usage (from patientrsi.sft): bash scripts/sft_train.sh <attempt>   (<attempt>/data, train_args.yaml, export_args.yaml)
set -euo pipefail
: "${OCD_SFT_ENV:?source scripts/env.sh first}"
for gpu in ${CUDA_VISIBLE_DEVICES//,/ }; do
  [[ ",$OCD_GPUS," == *",$gpu,"* ]] || { echo "GPU $gpu not in $OCD_GPUS" >&2; exit 2; }
done
attempt="$1"
export PYTHONPATH="$OCD_REPO/patient_sft/LlamaFactory/src:$OCD_REPO" PATH="$OCD_SFT_ENV/bin:$PATH"
export USE_V1=0 FORCE_TORCHRUN="${FORCE_TORCHRUN:-0}" NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
"$OCD_SFT_PY" -m patientrsi.sft_audit "$attempt"
"$OCD_SFT_PY" -m llamafactory.cli train "$attempt/train_args.yaml"
FORCE_TORCHRUN=0 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" "$OCD_SFT_PY" -m llamafactory.cli export "$attempt/export_args.yaml"
