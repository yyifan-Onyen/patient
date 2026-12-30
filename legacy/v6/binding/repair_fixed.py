"""Fallback identities, exact conditional ranking intervals, and seed deletion.

Additional analysis after viewing the test sensitivity range. This never
substitutes for the direct or joint tests registered in binding.analysis.
"""

import argparse
import math
from itertools import product
from statistics import mean

import numpy as np

from . import repair_match as exact
from . import repair_study as src
from .assessment import identity
from .freeze import commit, hashof, load

ROOT = src.ROOT / "quality"
POLICIES = src.FALLBACKS[1:]
STATES = tuple(product((0, 1), repeat=2))


def collect(b, c, base, rows, words):
    n = len(rows) // 4
    K = src.K
    method = {}
    for m, t in product(src.ARMS, src.TRIALS):
        file = src.output(b, m, t, "test", c)
        key = f"{m}-{t}"
        assert base["inputs"][key] == identity(str(file))
        with file.open() as fh:
            samples = [src.one_episode(fh, i, rows, words, "test", t) for i in range(0, len(rows), 4)]
            assert not fh.read()
        for label in src.FALLBACKS:
            assert all(
                base["methods"][key][label][key0] == mean(y[label][key0] for y in samples) for key0 in samples[0][label]
            )
        cells = np.array([x["cells"] for x in samples], dtype=np.int64)
        assert cells.shape == (n, 4, 2)
        apply = np.array([(x, x, y, y) for x, y in STATES])
        numbers = (cells[:, None, :, 0] + cells[:, None, :, 1] * apply).prod(axis=-1)
        assert numbers.shape == (n, 4)
        assert numbers.min() >= 0 and numbers.max() <= K**4
        assert math.isclose(numbers[:, 0].mean() / K**4, base["methods"][key]["strict"]["joint"], abs_tol=1e-14)
        method[m, t] = numbers
    return method


def run(b, c):
    digest = src.verify()
    path = src.ROOT / "test" / str(b) / f"{c}-3.json"
    original = load(path)
    assert original["spec"] == digest and original["trials"] == list(src.TRIALS)
    dest = ROOT / f"{b}-{c}.json"
    code = dict(match=identity(exact.__file__), script=identity(__file__), source=identity(str(path)), plan=digest)
    if dest.exists():
        assert load(dest)["identity"] == code
        print("checked", b, c, flush=True)
        return
    rows = src.material("test", c)
    src.unique_inputs(rows, c)
    words, ref = src.fallback(b, "test", c, rows)
    assert ref == original["standby"]
    n = len(rows) // 4
    masks = {"strict": [0] * n}
    counts = {}
    for label, answers in words.items():
        correct = [int(x == r["target"]) for x, r in zip(answers, rows[::2], strict=True)]
        idx = [u * 2 + v for u, v in zip(correct[::2], correct[1::2], strict=True)]
        masks[label] = idx
        counts[label] = dict(hit=sum(correct), joint=idx.count(3), episodes=n)
    method = collect(b, c, original, rows, words)
    results = {}
    denom = src.K**4 * n * len(src.TRIALS)
    for a, z in src.COMPARISONS:
        key = f"{a}-{z}"
        previous = original["effects"][key]["average"]
        matrix = np.stack([method[a, t] - method[z, t] for t in src.TRIALS])
        combined = matrix.sum(axis=0)
        branches = combined.tolist()
        sub = {}
        for label, idx in masks.items():
            diff = matrix[:, np.arange(n), idx].mean(axis=1) / src.K**4
            avg = float(diff.mean())
            assert math.isclose(avg, previous[label], abs_tol=1e-14)
            omitted = [float(np.delete(diff, j).mean()) for j in range(len(diff))]
            each = dict(seeds=diff.tolist(), average=avg, without=omitted)
            if label != "strict":
                meta = counts[label]
                bounds, low, high = exact.solve(branches, meta["hit"], meta["joint"])
                for w in (low, high):
                    assert sum(j.bit_count() for j in w) == meta["hit"] and w.count(3) == meta["joint"]
                assert all(
                    math.isclose(previous["fixed_" + k], u / denom, abs_tol=1e-14)
                    for k, u in zip(("low", "high"), bounds["unrestricted"], strict=True)
                )
                assert bounds["either"][0] <= int(combined[np.arange(n), idx].sum()) <= bounds["either"][1]
                each.update(bound=bounds, sums=[hashof(low), hashof(high)])
                print(
                    b,
                    c,
                    key,
                    label,
                    meta["hit"],
                    meta["joint"],
                    [round(x * 100, 2) for x in diff],
                    round(100 * avg, 2),
                    [(k, tuple(round(100 * y / denom, 2) for y in v)) for k, v in bounds.items()],
                    flush=True,
                )
            sub[label] = each
        results[key] = sub
    report = dict(identity=code, size=b, condition=c, denom=denom, episodes=n, methods=results, masks=counts)
    commit(dest, report)
    print("exact", b, c, hashof(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=(4, 8))
    parser.add_argument("--conditions", nargs="+", choices=src.CASES, default=src.CASES)
    args = parser.parse_args()
    for name in args.conditions:
        run(args.size, name)
