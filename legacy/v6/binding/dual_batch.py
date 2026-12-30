"""One bounded 8B test block at a verified training boundary.

Keep the primary block on card 7. Run only the transfer block, authorized
separately by freeze.evaluate, on card 6. Both tasks use the same core
weight receipt. Nothing here opens a result or changes the experiment grid.
"""

import argparse
import json
import os
import signal
import subprocess
import time

from . import core_batch as guard
from . import freeze
from .core_batch import OUT, parent, proc, stamp, status


def schedule(b):
    # Admissible child signatures of our specific supplement.sh. The output
    # slug and stdout path must also match, in addition to PID and owner.
    for t in ("27", "37", "47"):
        for a in ("paired", "shuffle", "uniform"):
            yield [a, t, "--support"], f"base-{b}-{a}-{t}-anchor", f"anchored-{a}-{t}"
            yield [a, t, "--lr", "1e-5", "--tag", "low"], f"base-{b}-{a}-{t}-low", f"low-{a}-{t}"
        for a in ("exact", "uncertain", "hard", "twin", "opportunity", "decoupled", "own"):
            yield [a, t, "--mode", "recall"], f"recall-{b}-{a}-{t}", f"recall-{a}-{t}"
        for a in ("relative", "jointnorm"):
            yield [a, t], f"base-{b}-{a}-{t}", f"branch-{a}-{t}"


def identify(b, pid, child):
    board = {4: "6", 8: "7"}[b]
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == board and child > 1 and pid > 1
    p = parent(b, pid)
    assert p[0] == "S" and (proc(pid) / "wchan").read_text().strip() == "do_wait"
    assert (proc(child) / "cwd").resolve() == guard.HERE
    assert (proc(pid) / "task" / str(pid) / "children").read_text().split() == [str(child)]
    prefix = [os.environ["PY"], "-u", "-m", "binding.augment", str(b)]
    matches = [(folder, tag) for argv, folder, tag in schedule(b) if prefix + argv == guard.argv(child)]
    assert len(matches) == 1
    folder, tag = matches[0]
    log = OUT / f"add-{b}-{tag}.log"
    assert (proc(child) / "fd/1").resolve() == log
    c = status(child)
    assert c[1] == pid and c[0] not in "TZ" and c[2] >= p[2]
    path = OUT / folder
    launch = json.loads((path / "launch.json").read_bytes())
    assert launch["pid"] == child and launch["gpu"] == board
    uuid = subprocess.check_output(["nvidia-smi", "-i", board, "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    assert launch["uuid"].lower() == uuid.strip().lower() and not (path / "done.json").exists()
    stamp("Checked", pid, p, child, c, log.name, launch)
    return p, c, path, board


def run(b, pid, child, mode):
    block = {4: "transfer", 8: "core"}[b]
    freeze.validate(8, block)
    assert not freeze.complete(8, block).exists()
    p, c, path, board = identify(b, pid, child)
    if mode == "check":
        return
    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0" and mode == "run"
    # Hold precisely the task's waiting driver, leaving the trainer untouched.
    # Recheck the recorded parent, full arguments and kernel start time
    # immediately before each signal. The project build lacks pidfd_open.
    try:
        assert status(child)[1:] == c[1:] and parent(b, pid) == p
        os.kill(pid, signal.SIGSTOP)
        time.sleep(0.15)
        assert parent(b, pid) == ("T", *p[1:])
        stamp("Holding waiting driver only", pid, "until", block, "finishes")
        while True:
            try:
                state, owner, start = status(child)
            except FileNotFoundError:
                break
            assert (owner, start) == c[1:]
            if state == "Z":
                break
            time.sleep(2)
        assert (path / "done.json").is_file()
        freeze.training(path.name)
        assert parent(b, pid) == ("T", *p[1:])
        cmd = ["nvidia-smi", "-i", board, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        free = int(subprocess.check_output(cmd, text=True))
        assert free > 74500, free
        stamp("Starting original test command", 8, block, board)
        subprocess.run([os.environ["PY"], "-u", "-m", "binding.freeze", "run", "8", block], check=True)
        assert freeze.complete(8, block).exists()
        stamp("Receipt present", 8, block)
    finally:
        if parent(b, pid) == ("T", *p[1:]):
            os.kill(pid, signal.SIGCONT)
            stamp("Released", pid)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("driver", type=int, choices=(4, 8))
    cli.add_argument("parent", type=int)
    cli.add_argument("child", type=int)
    cli.add_argument("mode", choices=("check", "run"))
    a = cli.parse_args()
    run(a.driver, a.parent, a.child, a.mode)
