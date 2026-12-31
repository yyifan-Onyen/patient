#!/usr/bin/env bash
# Create or verify an environment of the project:  bash scripts/setup_envs.sh [patient-rsi|patient-verl]
# patient-verl runs everything. patient-rsi is the earlier environment with TRL, kept to check earlier runs. verl does
# not work next to TRL 1.17.1 (it imports a class that TRL has removed).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
root="$(sed -n 's/^raid: *//p' "$repo/configs/base.yaml")"
[[ -n "$root" && -d "$root" ]] || { echo "Missing project RAID: $root" >&2; exit 1; }
name="${1:-patient-verl}"
case "$name" in
    patient-rsi) spec=environment.yml ;;
    patient-verl) spec=environment-verl.yml ;;
    *) echo "Unknown environment $name" >&2; exit 2 ;;
esac
prefix="$root/envs/$name"
conda="$(sed -n 's/^conda: *//p' "$repo/configs/base.yaml")"
export CONDA_PKGS_DIRS="$root/cache/conda-pkgs" CONDA_REGISTER_ENVS=false TMPDIR="$root/tmp"
export PIP_CACHE_DIR="$root/cache/pip" PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
# conda.anaconda.org is unreachable from this host and ~/.condarc points at a slow mirror; use prefix.dev's
# conda-forge mirror unless the caller sets CONDA_CHANNEL_ALIAS.
export CONDA_CHANNEL_ALIAS="${CONDA_CHANNEL_ALIAS:-https://repo.prefix.dev}"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$root/envs"
cd "$repo"
[[ -x "$prefix/bin/python" ]] || "$conda" env create -y -p "$prefix" -f "$spec"
"$prefix/bin/python" -m pip freeze >"$prefix.freeze.txt"
"$prefix/bin/python" -m pip check
