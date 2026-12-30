"""Run two locked evaluations at an existing trainer boundary on the same card.

Only the waiting shell for this run is held. The current training process
finishes on its own. Every subsequent training cell stays in the original order.
"""

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from .freeze import OUT, validate

HERE = Path.cwd()
PROCS = Path("/proc")


def stamp(*args):
    print(datetime.now(UTC).isoformat(), *args, flush=True)


def proc(pid):
    path = PROCS / str(pid)
    assert pid > 1 and path.stat().st_uid == os.getuid()
    return path


def argv(pid):
    return (proc(pid) / "cmdline").read_bytes().decode().rstrip("\0").split("\0")


def status(pid):
    fields = (proc(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
    return fields[0], int(fields[1]), int(fields[19])


def parent(b, pid):
    assert int((OUT / f"supplement-{b}.pid").read_text()) == pid
    assert (proc(pid) / "cwd").resolve() == HERE
    assert argv(pid) == ["bash", "binding/supplement.sh", str(b)]
    return status(pid)


def verify(b, pid, child, arm):
    board = {4: "6", 8: "7"}[b]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == board
    p = parent(b, pid)
    assert p[0] == "S" and (proc(pid) / "wchan").read_text().strip() == "do_wait"
    assert (proc(child) / "cwd").resolve() == HERE
    assert argv(child) == [os.environ["PY"], "-u", "-m", "binding.augment", str(b), arm, "27", "--support"]
    assert (proc(child) / "fd/1").resolve() == OUT / f"add-{b}-anchored-{arm}-27.log"
    c = status(child)
    assert c[1] == pid and c[0] not in "TZ" and c[2] >= p[2]
    assert (proc(pid) / "task" / str(pid) / "children").read_text().split() == [str(child)]
    logs = OUT / f"base-{b}-{arm}-27-anchor"
    launch = json.loads((logs / "launch.json").read_bytes())
    assert launch["pid"] == child and launch["gpu"] == board
    uid = (
        subprocess.check_output(["nvidia-smi", "-i", board, "--query-gpu=uuid", "--format=csv,noheader"], text=True)
        .strip()
        .lower()
    )
    assert uid == launch["uuid"].lower()
    stamp("Verified child", b, board, pid, p, child, c, launch)
    return board, p, c, logs


def run(a):
    b, pid, child, arm = a.size, a.parent, a.child, a.arm
    validate(b, "core")
    board, p, c, folder = verify(b, pid, child, arm)
    if a.mode == "check":
        return
    assert parent(b, pid) == p
    try:
        os.kill(pid, signal.SIGSTOP)
        time.sleep(0.15)
        assert parent(b, pid) == ("T", *p[1:])
        stamp("Holding only the waiting supplement driver", pid)
        while True:
            try:
                state, papa, start = status(child)
            except FileNotFoundError:
                break
            assert (papa, start) == c[1:]
            if state == "Z":
                break
            time.sleep(2)
        done = json.loads((folder / "done.json").read_bytes())
        stamp("Trainer complete", folder, done["end"])
        assert parent(b, pid) == ("T", *p[1:])
        free = int(
            subprocess.check_output(
                ["nvidia-smi", "-i", board, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
            )
        )
        assert free > 74500, free
        stamp("Starting the registered core and transfer blocks")
        subprocess.run(["bash", "binding/held.sh", str(b), board, "core", "transfer"], check=True)
    finally:
        if parent(b, pid) == ("T", *p[1:]):
            os.kill(pid, signal.SIGCONT)
            stamp("Released", pid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=(4, 8))
    parser.add_argument("parent", type=int)
    parser.add_argument("child", type=int)
    parser.add_argument("arm", choices=("paired", "shuffle", "uniform"))
    parser.add_argument("mode", choices=("check", "run"))
    run(parser.parse_args())
