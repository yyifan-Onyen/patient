"""Historical v5 training cost on GPUs 6 and 7. For v6 use analysis.acl_budgets.

* PatientRSI and its ablations: per round, ``round-<r>/timing.json`` (rollout, SFT and development check, written by
  ``patientrsi.iterate.record_time``); runs from before that file use the times of the stored stage chunks instead
  (from the first sampling chunk to the last fidelity chunk; SFT from the saved ``train_runtime``).
* GRPO: per generation, the time between consecutive ``grpo/gen-*/summary.json`` files (the updates of the previous
  generation, sampling, reading, reward). A gap over 3 x the median holds a restart between chunk jobs (and the chunk's
  development check); such a generation, and the first one, are charged the median, and the rest of the gap is
  reported apart as ``between_jobs``.
* Plain SFT: ``train_runtime`` in the saved training results.
Every job holds both GPUs for its whole duration, so GPU-hours = 2 x wall-clock hours.

Usage: ``python -m analysis.cost <runs> <checkpoints> <run> [...]`` prints one JSON object per run.
"""

import argparse
import json
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

from ocd_bench.store import read_json

GPUS = 2


def chunk_span(folder: Path) -> tuple[float, float] | None:
    times = sorted(p.stat().st_mtime for p in folder.rglob("chunk-*.json"))
    return (times[0], times[-1]) if times else None


def train_runtime(ckpt: Path) -> float | None:
    found = sorted(ckpt.rglob("train_results.json"))
    return float(read_json(found[-1])["train_runtime"]) if found else None


def rsi_rounds(run_dir: Path, ckpt_dir: Path, k: int) -> list[dict[str, Any]]:
    out = []
    for folder in sorted(run_dir.glob("round-*"), key=lambda p: int(p.name.split("-")[1])):
        r = int(folder.name.split("-")[1])
        items = read_json(folder / "items.json") if (folder / "items.json").exists() else []
        entry: dict[str, Any] = {"round": r, "pairs": len(items), "replies": len(items) * 2 * k}
        timing = folder / "timing.json"
        if timing.exists():
            entry |= {"seconds": read_json(timing)["seconds"], "source": "timing.json"}
        else:
            span = chunk_span(folder / "rollout")
            entry["seconds"] = {
                "rollout": span[1] - span[0] if span else None,
                "sft": train_runtime(ckpt_dir / f"round-{r}"),
            }
            entry["source"] = "chunk times (rollout from its first stored chunk) + train_runtime"
        out.append(entry)
    return out


def grpo_generations(run_dir: Path) -> dict[str, Any]:
    times = sorted(p.stat().st_mtime for p in (run_dir / "grpo").glob("gen-*/summary.json"))
    gaps = [b - a for a, b in pairwise(times)]
    replies = sum(read_json(p)["replies"] for p in (run_dir / "grpo").glob("gen-*/summary.json"))
    typical = median(gaps) if gaps else 0.0
    normal = [g for g in gaps if g <= 3 * typical]
    boundary = [g - typical for g in gaps if g > 3 * typical]
    seconds = sum(normal) + typical * (len(boundary) + 1)
    return {
        "generations": len(times),
        "replies": replies,
        "seconds_per_generation": gaps,
        "seconds": seconds,
        "between_jobs": boundary,
    }


def describe(runs: Path, checkpoints: Path, run: str, k: int = 8) -> dict[str, Any]:
    run_dir, ckpt = runs / run, checkpoints / run
    out: dict[str, Any] = {"run": run}
    if (run_dir / "grpo").exists():
        out["grpo"] = grpo_generations(run_dir)
        seconds = out["grpo"]["seconds"]
        replies = out["grpo"]["replies"]
    elif any(run_dir.glob("round-*")):
        out["rounds"] = rsi_rounds(run_dir, ckpt, k)
        seconds = sum(v or 0.0 for r in out["rounds"] for v in r["seconds"].values())
        replies = sum(r["replies"] for r in out["rounds"])
    else:
        seconds, replies = train_runtime(ckpt) or 0.0, 0
        out["sft_seconds"] = seconds
    out |= {"replies": replies, "wall_hours": seconds / 3600, "gpu_hours": GPUS * seconds / 3600}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        print(json.dumps(describe(args.runs, args.checkpoints, name)))


if __name__ == "__main__":
    main()
