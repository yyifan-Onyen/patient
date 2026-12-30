# Source from the repository root: `source scripts/env.sh`. Paths come from configs/base.yaml (raid, gpus).
# All writable runtime state (caches, temporary files, sockets) lives on the project RAID (AGENTS.md).
OCD_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OCD_RAID="$(sed -n 's/^raid: *//p' "$OCD_REPO/configs/base.yaml")"
OCD_GPUS="$(sed -n 's/^gpus: *\[\(.*\)\]/\1/p' "$OCD_REPO/configs/base.yaml" | tr -d ' ')"
[[ -d "$OCD_RAID" && -n "$OCD_GPUS" ]] || { echo "configs/base.yaml must set raid and gpus" >&2; return 1; }
export OCD_REPO OCD_RAID OCD_GPUS
export OCD_RUNTIME_ENV="$OCD_RAID/envs/${OCD_ENV:-patient-verl}"
export OCD_PY="$OCD_RUNTIME_ENV/bin/python"
export PYTHONPATH="$OCD_REPO" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="$OCD_RAID/cache/hf" XDG_CACHE_HOME="$OCD_RAID/cache" HF_DATASETS_CACHE="$OCD_RAID/cache/datasets"
export TMPDIR="$OCD_RAID/tmp" TMP="$OCD_RAID/tmp" TEMP="$OCD_RAID/tmp"
export CUDA_CACHE_PATH="$OCD_RAID/cache/cuda" TRITON_CACHE_DIR="$OCD_RAID/cache/triton"
export VLLM_CACHE_ROOT="$OCD_RAID/cache/vllm" VLLM_CONFIG_ROOT="$OCD_RAID/cache/vllm-config"
export TORCHINDUCTOR_CACHE_DIR="$OCD_RAID/cache/inductor" TORCH_EXTENSIONS_DIR="$OCD_RAID/cache/extensions"
export FLASHINFER_WORKSPACE_BASE="$OCD_RAID/cache/flashinfer" MPLCONFIGDIR="$OCD_RAID/cache/mpl"
export NUMBA_CACHE_DIR="$OCD_RAID/cache/numba" RUFF_CACHE_DIR="$OCD_RAID/cache/ruff" WANDB_DISABLED=true HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$TMPDIR" "$OCD_RAID/runs/ocd_rsi" "$OCD_RAID/data/ocd_rsi" "$OCD_RAID/checkpoints/ocd_rsi"
