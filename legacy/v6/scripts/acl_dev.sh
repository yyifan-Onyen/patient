#!/usr/bin/env bash
# One GPU 5 controller. Generate matched draws, then score with each reader.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ../../scripts/env.sh; export PYTHONPATH="$PWD:$OCD_REPO"
export CUDA_VISIBLE_DEVICES="" CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
for target in "$OCD_PY" "$CUDA_HOME" "$LD_PRELOAD"; do
    case "$(readlink -f "$target")/" in "$OCD_RUNTIME_ENV"/*) ;; *) exit 2 ;; esac
done
(( $# > 0 )) || { echo "Usage: bash scripts/acl_dev.sh model [model ...]" >&2; exit 2; }
tasks=()
for model in "$@"; do tasks+=("$model:core,slots,persona"); done
"$OCD_PY" -m analysis.acl_wave "${tasks[@]}"
"$OCD_PY" -m analysis.acl_detail "$@"
"$OCD_PY" -m analysis.acl_wave "$@" --reader J8
"$OCD_PY" -m analysis.acl_fidelity "$@" --split dev
