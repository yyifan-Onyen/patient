"""Inspect immutable weight blocks, completed training and held data.

Presence counts do not authorize results. Verification hashes only finished
receipts and never compares outcomes or writes a progression file.
"""

import argparse
import json
from pathlib import Path

from . import freeze
from .positive_eval import name as update
from .positive_eval import names, trained


def report(b, design, verify):
    out = freeze.OUT
    families, records, owners = {}, {}, set()
    feedback = 0
    for key in freeze.FAMILIES:
        jobs = design["jobs"][f"{b}-{key}"]
        adapters = {e["name"] for e in jobs if not e["name"].startswith(("frozen-", "legacy-"))}
        assert not owners & adapters
        owners.update(adapters)
        done = sorted(tag for tag in adapters if (out / tag / "done.json").is_file())
        for tag in done:
            if verify:
                freeze.training(tag)
            feedback += freeze.load(out / tag / "done.json")["feedback"]
        activated = freeze.group_path(b, key).exists()
        if activated:
            assert len(done) == len(adapters)
            if verify:
                freeze.validate(b, key)
        families[key] = dict(
            expected=len(adapters), present=len(done), active=activated, missing=sorted(adapters - set(done))
        )
    assert len(owners) == 117
    for block in freeze.BLOCKS:
        jobs = design["jobs"][f"{b}-{block}"]
        files = [Path(e["path"]) for e in jobs]
        active = families["core" if block == "transfer" else block]["active"]
        size = [design["population"][e["condition"]]["rows"] * freeze.K for e in jobs]
        exists = [p.is_file() and p.with_suffix(".json").is_file() for p in files]
        complete = freeze.complete(b, block)
        if complete.exists():
            assert all(exists) and active
            if verify:
                assert freeze.hashof(freeze.load(complete)) == freeze.hashof(freeze.receipt(b, block))
        if not active:
            assert not any(exists)
        records[block] = dict(
            expected=len(files),
            present=sum(exists),
            complete=complete.exists(),
            draws=sum(size),
            sealed_draws=sum(size) if complete.exists() else 0,
        )
    extra = list(names(b))
    assert len(extra) == 12
    count = 0
    for key, trial in extra:
        if (out / update(b, key, trial) / "done.json").exists():
            if verify:
                trained(b, key, trial)
            count += 1
    return dict(
        size=b,
        training=families,
        other_training=count,
        columns=records,
        feedback=feedback,
        complete=all(x["complete"] for x in records.values()),
        sealed_draws=sum(x["sealed_draws"] for x in records.values()),
        required_draws=sum(x["draws"] for x in records.values()),
    )


def main():
    assert __debug__
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--details", action="store_true")
    args = cli.parse_args()
    scope = freeze.design()
    data = [report(b, scope, args.verify) for b in freeze.SIZES]
    ready = all(d["complete"] for d in data)
    if args.verify and ready:
        freeze.verified()
    if args.details:
        print(json.dumps(data, sort_keys=True, indent=2))
        return
    for d in data:
        n = sum(x["present"] for x in d["training"].values())
        print(
            f"{d['size']}B   training {n}/117   feedback {d['feedback']:,}   "
            f"extra {d['other_training']}/12   sealed draws {d['sealed_draws']:,}/{d['required_draws']:,}"
        )
        for key, block in d["columns"].items():
            units = d["training"].get(key)
            state = "core" if not units else f"{units['present']}/{units['expected']}"
            print(
                f"   {key:10s} weights {state:5s}   columns {block['present']:3d}/{block['expected']:3d}   "
                f"receipt {block['complete']}"
            )
    print("All receipts present", ready)
    print("Verified received blocks." if args.verify else "Use --verify to validate the received blocks.")


if __name__ == "__main__":
    main()
