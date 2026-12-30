"""Record the first-seed development decision separately from the final test lock."""

import argparse
import json
import time
from statistics import mean

from ocd_bench.store import digest, read_json, write_json
from patientrsi.evaluate import REFERENCES, freeze, identity
from patientrsi.protocol import ROOT, SEEDS, STEPS

from .acl_stats import paired
from .acl_tables import PRIMARY, read

KEYS = ("DA", "OR", "F", "distinct", "copy", "words", "DA_screened")
CANDIDATES = ("paired", "anchor")
MAIN = ("sft", "dpo", "vanilla")


def evidence(name, coverage="core"):
    result = read("dev", name, PRIMARY, coverage)
    assert result["n_cases"] == len(result["per_patient"]) == 60
    assert result["audits"] == 2 * result["n_pairs"]
    assert result["n_pairs"] == (420 if coverage == "core" else 1140)
    assert abs(result["DA"] - mean(result["per_patient"].values())) < 1e-9
    summary = {k: result[k] for k in KEYS}
    return dict(**summary, policy=identity(name), protocol=PRIMARY, hash=digest(result))


def write_once(file, info):
    if file.exists():
        saved = read_json(file)
        if {k: v for k, v in saved.items() if k != "time"} != info:
            raise ValueError(f"Decision already recorded in {file}")
        return saved
    result = info | dict(time=time.time())
    write_json(file, result)
    return result


def choose():
    seed = SEEDS[0]
    names = [f"{m}-{seed}" for m in CANDIDATES]
    summaries = {m: evidence(m) for m in names}
    contrast = paired(*[[read("dev", n)["per_patient"]] for n in names[::-1]])
    decision = "anchor" if contrast["delta"] > 0 else "paired"
    assert sum(v["DA"] for v in summaries.values()) > 0
    record = dict(
        method=decision,
        dev_evidence=summaries,
        primary="DA",
        step=STEPS,
        seed=seed,
        anchor_minus_median=contrast,
    )
    return write_once(ROOT / "replication.json", record)


def lock(reason):
    if not reason.strip():
        raise ValueError("Record the scientific justification for the test decision")
    first = read_json(ROOT / "replication.json")
    method = first["method"]
    runs = {n: evidence(n) for n in REFERENCES}
    for m in (*MAIN, method):
        ready = []
        for seed in SEEDS:
            n = f"{m}-{seed}"
            if (ROOT / "summary/dev" / PRIMARY / "core" / (n + ".json")).exists():
                runs[n] = evidence(n)
                ready.append(n)
        if not ready:
            raise ValueError(f"No development data for {m}")
    record = dict(
        method=method,
        criterion="Final update, development DA, with separate response diagnostics",
        replication=digest(first),
        dev_evidence=runs,
        reason=reason,
        step=STEPS,
        seeds=SEEDS,
        test_cases=240,
        primary="core",
        reader=PRIMARY,
        threshold=read("dev", "base")["threshold"],
        wording="dev",
    )
    write_once(ROOT / "selection.json", record)
    return freeze(method)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["replicate", "lock", "progress"])
    p.add_argument("--reason", default="")
    args = p.parse_args()
    if args.action == "replicate":
        print(json.dumps(choose(), indent=2))
    elif args.action == "lock":
        summary = lock(args.reason)
        print("Frozen", summary["time"], list(summary["models"]))
    else:
        for file in sorted((ROOT / "summary/dev" / PRIMARY / "core").glob("*.json")):
            print(file.stem, {k: round(v, 4) for k, v in read_json(file).items() if k in KEYS})


if __name__ == "__main__":
    main()
