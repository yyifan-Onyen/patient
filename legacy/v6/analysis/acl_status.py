"""Summarize local progress from live process ids, trainer logs and atomically committed files."""

import json
import time
from pathlib import Path
from statistics import mean

from patientrsi.protocol import CKPT, ROOT, STEPS


def live(pid):
    try:
        base = Path("/proc") / str(pid)
        stat = (base / "stat").read_text().split(") ")[1][:1]
        return stat != "Z" and bool((base / "cmdline").read_bytes())
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False


def status():
    print(time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    for launch in sorted(ROOT.glob("*/launch.json")):
        run = launch.parent
        spec = json.loads((run / "spec.json").read_text())["result"]
        if spec["steps"] != STEPS:
            continue
        info = json.loads(launch.read_text())
        log = ROOT / f"{run.name}.log"
        steps = sum("{'loss':" in line for line in log.open()) if log.exists() else 0
        check = max(
            [int(f.parent.name.split("-")[1]) for f in (CKPT / run.name).glob("checkpoint-*/trainer_state.json")] + [0]
        )
        done = run / "done.json"
        duration = (json.loads(done.read_text())["end"] if done.exists() else time.time()) - info["start"]
        stage = "done" if done.exists() else "running" if live(info["pid"]) else "interrupted"
        times = sorted((run / "draws").glob("*.json"))[-12:]
        extra = ""
        if len(times) > 1:
            d = [json.loads(p.read_text()) for p in times]
            step = (times[-1].stat().st_mtime - times[0].stat().st_mtime) / (len(times) - 1)
            extra = f" recent {step:.1f}s/step, judge {mean(r['judging'] for r in d):.1f}s"
        print(
            f"GPU{info['gpu']} {run.name:<18} {stage} {max(steps, check)}/{STEPS} ckpt {check}, "
            f"{duration / 60:.1f}m{extra}"
        )
    for f in sorted(ROOT.glob("chain*.json")):
        data = json.loads(f.read_text())
        print(f.stem, "active" if live(data["pid"]) else "exited")
    for f in sorted(ROOT.glob("*.pid")):
        if f.name.startswith("chain"):
            continue
        if live(int(f.read_text().strip())):
            log = f.with_suffix(".log")
            print(f.stem, "live", log.read_text().splitlines()[-1][:98] if log.is_file() and log.stat().st_size else "")


if __name__ == "__main__":
    status()
