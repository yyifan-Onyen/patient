#!/usr/bin/env bash
# Create or verify the single TRL and vLLM environment used by all v6 methods.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
root="$(sed -n 's/^raid: *//p' "$repo/configs/base.yaml")"
[[ -n "$root" && -d "$root" ]] || { echo "Missing project RAID: $root" >&2; exit 1; }
prefix="$root/envs/patient-rsi"
conda="$(sed -n 's/^conda: *//p' "$repo/configs/base.yaml")"
export CONDA_PKGS_DIRS="$root/cache/conda-pkgs" CONDA_REGISTER_ENVS=false TMPDIR="$root/tmp"
export PIP_CACHE_DIR="$root/cache/pip" PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
# conda.anaconda.org is unreachable from this host and ~/.condarc points at a slow mirror; use prefix.dev's
# conda-forge mirror unless the caller sets CONDA_CHANNEL_ALIAS.
export CONDA_CHANNEL_ALIAS="${CONDA_CHANNEL_ALIAS:-https://repo.prefix.dev}"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$root/envs"
cd "$repo"
[[ -x "$prefix/bin/python" ]] || "$conda" env create -y -p "$prefix" -f environment.yml
"$prefix/bin/python" -m pip freeze >"$prefix.freeze.txt"
"$prefix/bin/python" -c 'import torch, transformers, peft, trl; print(torch.__version__, transformers.__version__, peft.__version__, trl.__version__)'
