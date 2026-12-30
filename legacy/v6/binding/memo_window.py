"""Run a finite range of the registered voice-memo chunks.

The scheduler can share one device with a fit. It can end only between
whole, previously defined chunks. Reconstruct the unmodified chunk tags
and validate the readback with the original verifier.
"""

import argparse
import time

from . import memo_study as study


def selected(size, part, stage, view, lower, upper):
    n = 0
    for i, (path, tag, items) in enumerate(study.chunks(part, size, stage, view)):
        n += 1
        if i < lower or i >= upper:
            continue
        yield i, path, tag, items
    if not 0 <= lower < upper <= n:
        raise ValueError((lower, upper, n))


def test():
    part = "test"
    for view in study.VIEWS:
        n = len(list(study.chunks(part, 8, "full", view)))
        count = 0
        paths = set()
        for a, b in ((0, n // 2), (n // 2, n)):
            for i, p, t, x in selected(8, part, "full", view, a, b):
                assert i == count and p not in paths
                assert t["keys"] and len(t["keys"]) == len(x)
                count += 1
                paths.add(p)
        assert n == count
        # Recheck all existing small-reader records using the same boundary formula.
        for _i, p, t, x in selected(4, part, "full", view, 0, n):
            study.verify(study.load(p), t, x)
        print("validated", part, view, n, study.lock())


def run(b, part, stage, view, start, stop):
    plan = study.lock()
    tasks = list(selected(b, part, stage, view, start, stop))
    assert len(tasks) == stop - start
    print("Range", start, stop, plan, flush=True)
    engine = study.inference.local.Reader(b, batch=study.BATCH)
    for i, path, tag, items in tasks:
        begin = time.monotonic()
        if not path.exists():
            values, cost = study.inference.apply(engine, stage, items, view)
            doc = dict(tag=tag, values=values, cost=cost, placement=engine.placement)
            study.verify(doc, tag, items)
            study.commit(path, doc)
        item = study.load(path)
        study.verify(item, tag, items)
        print(
            part, b, stage, view, i, len(items), round(time.monotonic() - begin, 2), study.hashof(item)[:18], flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("test", "run"))
    cli.add_argument("--size", type=int, choices=study.SIZES)
    cli.add_argument("--part", choices=study.m.N)
    cli.add_argument("--stage", choices=study.STAGES)
    cli.add_argument("--view", choices=study.VIEWS)
    cli.add_argument("--start", type=int)
    cli.add_argument("--stop", type=int)
    a = cli.parse_args()
    if a.action == "test":
        test()
    else:
        run(a.size, a.part, a.stage, a.view, a.start, a.stop)
