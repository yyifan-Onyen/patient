"""Parallelize the existing per-column parser after a block receipt.

This stage returns only the number of validated files and raw draws. The
separate, unchanged binding.analysis command still requires all twelve
receipts before comparing methods. Each parser cache includes the raw file,
meta and source hashes. It remains an input only to the original analysis.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import analysis, freeze
from .results import record_path

COLUMNS = tuple(v for v in freeze.BLOCKS if v != "form")


def parsed(job):
    policy, condition, split, expected = job
    obj = analysis.cached(policy, split, condition)
    assert obj and obj["split"] == split and obj["trial"] == policy.trial
    assert obj["name"] == policy.name and obj["mode"] == policy.mode
    assert obj["condition"] == condition and obj["compute"]["N"] == expected
    return expected


def prepare(size, block, split, workers):
    design = freeze.design()
    entries = design["jobs"][f"{size}-{block}"]
    if split == "test":
        receipt = freeze.load(freeze.complete(size, block))
        assert freeze.hashof(receipt) == freeze.hashof(freeze.receipt(size, block))
    jobs = []
    seen = set()
    for (run, key), record in zip(freeze.jobs(size, block), entries, strict=True):
        target = record_path(*run.args("test", key))
        assert target == Path(record["path"]) and target not in seen
        seen.add(target)
        if split == "dev" and key != "main":
            continue
        number = 7680 if split == "dev" else design["population"][key]["rows"] * freeze.K
        jobs.append((run, key, split, number))
    assert jobs
    with ProcessPoolExecutor(max_workers=workers) as pool:
        observations = sum(pool.map(parsed, jobs, chunksize=2))
    assert observations == sum(x[-1] for x in jobs)
    print("Validated", split, size, block, len(jobs), "columns", observations, "draws", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=freeze.SIZES)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("blocks", choices=COLUMNS, nargs="+")
    p.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    options = p.parse_args()
    assert __debug__ and len(set(options.blocks)) == len(options.blocks)
    for name in options.blocks:
        prepare(options.size, name, options.split, options.workers)
