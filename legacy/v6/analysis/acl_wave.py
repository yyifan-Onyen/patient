"""Evaluate a list of ready policies. Keep the training judge alive between phases."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from ocd_bench.store import read_json, write_json
from patientrsi.evaluate import Generator, check_policy, generate, path
from patientrsi.protocol import CONFIG, ROOT, pool
from patientrsi.readout import collect, test_pool

from .acl_q8 import Existing8B
from .acl_review import review
from .acl_style import analyze

PARTS = ("core", "slots", "persona")


def tasks(spec):
    name, _, parts = spec.partition(":")
    parts = parts.split(",") if parts else ["core"]
    if not name or not set(parts) <= set(PARTS) or len(parts) != len(set(parts)):
        raise ValueError(spec)
    return name, parts


def pending(split, name, part):
    key = check_policy(split, name)
    target = path(split, name, part) / "generated.json"
    if not target.exists():
        return True
    if read_json(target)["model"] != key:
        raise ValueError(f"Identity mismatch for {target}")
    return False


def free_mib(gpu):
    cmd = ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd))


def wait_memory(gpu, amount):
    while free_mib(gpu) < amount:
        print(time.ctime(), "waiting for memory", gpu, amount, flush=True)
        time.sleep(15)


def make_samples(split, gpu, fraction, todo):
    if os.environ["CUDA_VISIBLE_DEVICES"] != str(gpu):
        raise ValueError("Unexpected device")
    wait_memory(gpu, int(81600 * fraction) + 2000)
    engine = Generator(fraction)
    for name, parts in todo:
        if name == "q8":
            continue
        for part in parts:
            if pending(split, name, part):
                generate(engine, split, name, part)


def summarize(split, name, protocol, full):
    stats = review(split, name, protocol, "full" if full else "core")
    keys = ("DA", "OR", "F", "distinct", "copy", "redraw", "rephrase", "OR_slot")
    print("SUMMARY", protocol, split, name, {k: round(stats[k], 5) for k in keys if stats.get(k) is not None})


def wave(args):
    gpu, split = args.gpu, args.split
    todo = [tasks(t) for t in args.tasks]
    if args.child:
        make_samples(split, gpu, args.gen_fraction, todo)
        return
    if len({name for name, _ in todo}) != len(todo):
        raise ValueError("List each checkpoint once with comma-separated parts")
    queue = [(n, p) for n, parts in todo for p in parts if pending(split, n, p)]
    tester = test_pool(gpu, args.fraction)
    if any(name != "q8" for name, _ in queue):
        # This ends only the local 14B evaluation worker, with launch-PID validation.
        tester.stop("judge_hi")
        subprocess.run(
            [sys.executable, "-m", "analysis.acl_wave", *sys.argv[1:], "--child"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
            check=True,
        )
    for name, part in queue:
        if name == "q8":
            generate(Existing8B(), split, name, part)
    for name, parts in todo:
        if "persona" in parts:
            probe = analyze(split, name)
            write_json(ROOT / "summary" / split / "style" / f"{name}.json", probe)
            print("STYLE", name, probe["accuracy"])
    if args.reader == "off":
        return
    workers = tester if args.reader == "J14" else pool()
    if args.reader == "J14" and not workers.info("judge_hi", 0):
        wait_memory(gpu, int(81600 * args.fraction) + 1500)
    for name, parts in todo:
        protocol = f"{args.reader}-standard-{args.consistency}"
        for part in parts:
            if part == "persona":
                continue
            collect(workers, split, name, part, args.reader, consistency=args.consistency)
            if args.consistency == "sample":
                summarize(split, name, protocol, part == "slots")
    if args.stop and args.reader == "J14":
        tester.stop("judge_hi")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="+", help="run[:core,slots,persona] or run@step[:core]")
    p.add_argument("--gpu", type=int, default=5, choices=CONFIG["gpus"])
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--fraction", type=float, default=0.51)
    p.add_argument("--gen-fraction", type=float, default=0.34)
    p.add_argument("--reader", choices=["J14", "J8", "off"], default="J14")
    p.add_argument("--consistency", choices=["none", "sample"], default="sample")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not args.child:
        Path(ROOT).mkdir(exist_ok=True, parents=True)
    wave(args)


if __name__ == "__main__":
    main()
