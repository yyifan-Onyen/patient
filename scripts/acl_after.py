"""Schedule v6 jobs behind an identified local training run. Never controls foreign processes."""

import os
import subprocess
import sys
import time
from pathlib import Path

from ocd_bench.store import read_json, write_json
from patientrsi.protocol import CONFIG, ROOT


def wait_for(name):
    folder = ROOT / name
    while not (folder / "done.json").exists():
        if (folder / "launch.json").exists():
            info = read_json(folder / "launch.json")
            proc = Path(f"/proc/{info['pid']}")
            if not proc.exists():
                if (folder / "done.json").exists():
                    break
                raise RuntimeError(f"Producer exited without done.json for {name}")
        time.sleep(6)
    done = read_json(folder / "done.json")
    if done["steps"] != 125 or done["replies"] != 32000:
        raise ValueError(f"Incomplete producer {name}")


def main(gpu, previous, *jobs):
    gpu = int(gpu)
    assert gpu in CONFIG["gpus"]
    write_json(ROOT / f"chain{gpu}.json", dict(previous=previous, jobs=jobs, pid=os.getpid()))
    wait_for(previous)
    time.sleep(6)
    for job in jobs:
        method, seed = job.split(":")
        if method == "selected":
            decision = ROOT / "replication.json"
            print(time.ctime(), gpu, "waiting for dev selection", flush=True)
            while not decision.exists():
                time.sleep(10)
            choice = read_json(decision)
            method = choice["method"]
            if method not in ("paired", "anchor") or not choice.get("dev_evidence"):
                raise ValueError("Expected a documented development decision")
            job = f"{method}:{seed}"
        name = f"{method}-{seed}"
        if (ROOT / name / "done.json").exists():
            continue
        if (ROOT / name / "launch.json").exists():
            wait_for(name)
            continue
        print(time.ctime(), gpu, job, flush=True)
        while (
            int(
                subprocess.check_output(
                    ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
                )
            )
            < 36500
        ):
            time.sleep(20)
        if method == "dpo" and not (ROOT / "preferences/pairs.jsonl").exists():
            raise RuntimeError("Preference dataset missing")
        subprocess.run(["bash", "scripts/acl_queue.sh", str(gpu), job], check=True)
        wait_for(name)
    print(time.ctime(), "done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
