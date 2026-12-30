"""Read the replies again without their stage directions (``analysis.stage``): reaction, manner and case, Qwen3-14B.

The replies are those already sampled. They are copied to a run folder of their own, and only their text changes, so
every reply is judged with the same question and the same order of options as before.

    PATIENT_CONFIG=eightspoken.yaml CUDA_VISIBLE_DEVICES=5 $OCD_PY -m analysis.spoken cross-8b/balanced-20261207
"""

import argparse
import os

from ocd_bench.store import digest, read_json, write_json
from patientrsi import readout, traits
from patientrsi.protocol import CONFIG, ROOT

from .acl_review import review
from .cross import OLD, READER, RUNS, load
from .stage import spoken

KEYS = ("DA", "joint", "manner", "case", "F_core", "OR")


def store(full, split):
    """Copy the sampled replies of one policy without stage directions."""
    run, name = full.split("/")
    files = sorted(traits.folder(run, split, name).glob("sample-*.json"))
    if not files:
        raise FileNotFoundError(full)
    for f in files:
        data = read_json(f)
        replies = [r | {"text": spoken(r["text"])} for r in data["result"]["replies"]]
        out = {"input_hash": digest([full, data["input_hash"], replies]), "result": {"replies": replies, "duration": 0}}
        write_json(traits.folder(CONFIG["run"], split, name) / f.name, out)
    return name


def policy(split, name):
    """A copy is identified by its replies. It has no weights of its own."""
    files = sorted(traits.folder(CONFIG["run"], split, name).glob("sample-*.json"))
    return digest([read_json(f)["input_hash"] for f in files])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--fraction", type=float, default=0.5)
    args = p.parse_args()
    if not CONFIG["run"].endswith("-spoken"):
        raise SystemExit("Use fourspoken.yaml or eightspoken.yaml")
    names = [store(full, args.split) for full in args.names]
    if len(set(names)) != len(names):
        raise SystemExit("Two policies share a name")
    gpu, readout.check_policy = int(os.environ["CUDA_VISIBLE_DEVICES"]), policy
    readout.score_many(gpu, names, args.split, "J14", ["core"], "standard", "sample", args.fraction, None)
    traits.read_many(gpu, [f"{CONFIG['run']}/{n}" for n in names], args.split, args.fraction)
    value = read_json(RUNS / OLD / "summary/dev" / READER / "core/base.json")["threshold"]  # as analysis.cross
    for full, name in zip(args.names, names, strict=True):
        review(args.split, name, READER, value=value)
        for tag, x in (
            ("as sampled", load(*full.split("/"), args.split)),
            ("spoken", load(ROOT.name, name, args.split)),
        ):
            print(f"{full:32s} {tag:11s}", *[f"{k} {100 * x[k]:5.1f}" for k in KEYS], flush=True)


if __name__ == "__main__":
    main()
