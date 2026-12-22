#!/usr/bin/env bash
# One vLLM worker (ocd_bench.inference.worker) in the patient-rsi environment, with that environment's libstdc++ and
# nvcc (FlashInfer JIT). Started by ocd_bench.inference.client with CUDA_VISIBLE_DEVICES set to one allowed GPU.
set -euo pipefail
: "${OCD_RUNTIME_ENV:?source scripts/env.sh first}"
[[ ",$OCD_GPUS," == *",$CUDA_VISIBLE_DEVICES,"* ]] || { echo "GPU $CUDA_VISIBLE_DEVICES not in $OCD_GPUS" >&2; exit 2; }
export LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export CUDA_HOME="$OCD_RUNTIME_ENV" PATH="$OCD_RUNTIME_ENV/bin:$PATH"
exec "$OCD_RUNTIME_ENV/bin/python" -m ocd_bench.inference.worker "$@"
