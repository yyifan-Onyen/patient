"""Recompute the public diary contrasts from integer predictions and targets.

This standalone file does not import training, evaluation or benchmark code.
Run inside the archive with CPython 3.11 and NumPy 2.3.5.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read():
    if not __debug__:
        raise RuntimeError("The checks require standard Python execution.")
    items = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, key = line.split("  ")
        assert key and Path(key).name == key and key not in items
        assert hashlib.sha256((ROOT / key).read_bytes()).hexdigest() == digest, key
        items[key] = digest
    assert set(items) == {"replay.py", "README.md", "study.json", "release.npy", "paired.npy"}
    return json.loads((ROOT / "study.json").read_text())


def bands(center, draws, method):
    s = draws.std(axis=0, ddof=1)
    valid = s > 1.0e-12
    z = np.abs((draws[:, valid] - center[valid]) / s[valid])
    cut = float(np.quantile(z.max(1), 0.95, method=method))
    out = np.column_stack((center, center - cut * s, center + cut * s))
    return cut, out


def verify(out, ref):
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-10)


def get_predictions(study, key, expected):
    a = np.load(ROOT / (key + ".npy"), allow_pickle=False)
    assert tuple(a.shape) == expected and a.dtype == np.int8
    ids = study[key]["systems"]
    assert len(ids) == len(set(ids)) == expected[0] and ids[0] == "gold"
    assert ids[1:33] == ["shuffle-" + str(n) for n in range(101, 133)]
    assert np.all((a[0] >= 0) & (a[0] < study["widths"]))
    assert np.all((a >= -2) & (a < study["widths"]))
    return a, ids


def release(study):
    r = study["release"]
    a, ids = get_predictions(study, "release", (52, 4, 120, 18))
    exact = (a == a[0]).mean(axis=-1)
    accuracy = dict(zip(ids, exact, strict=True))
    accuracy["mean-shuffled"] = exact[1:33].mean(0)
    for name, v in r["scores"].items():
        verify(accuracy[name].mean(1), v)
    rows = r["comparisons"]
    assert len(rows) == 18
    diff = np.stack([accuracy[x["a"]] - accuracy[x["b"]] for x in rows])
    persons = diff.mean(1).T
    rng = np.random.default_rng(76197)
    weights = rng.multinomial(120, np.ones(120) / 120, size=20000)
    cut, interval = bands(persons.mean(0), (weights @ persons) / 120, "higher")
    verify(cut, r["cut"])
    verify(interval, [v["values"] for v in rows])
    print("Released test records, 4 fits x 120 records x 18 questions")
    for h in ["linked", "mean-shuffled", "totals", "answer-grid-direct", "DSNBF-direct"]:
        print(h, round(accuracy[h].mean() * 8640, 4), "/ 8640")
    for v, (point, lo, hi) in zip(rows, interval, strict=True):
        print(v["a"], "-", v["b"], *np.round(100 * np.array([point, lo, hi]), 4))


def months(study):
    r = study["paired"]
    a, ids = get_predictions(study, "paired", (37, 64, 120, 2, 2, 18))
    y = a[0]
    same = np.all(y[..., 0, :] == y[..., 1, :], axis=2)
    changed = same & (y[:, :, 0, 0, :] != y[:, :, 1, 0, :])
    assert changed.shape == (64, 120, 18) and changed.sum() == 29091
    hit = a == y
    correct = hit.sum(axis=(2, 3, 4, 5))
    all_four = hit.all(axis=(3, 4)) & changed[None]
    wins = all_four.sum(axis=(2, 3))
    denominator = np.stack([np.full(64, y[0].size), changed.sum(axis=(1, 2))], axis=1)
    arr = np.stack([correct, wins], axis=2)
    counts = dict(zip(ids, arr, strict=True))
    # A single random calendar must be used for all four predictions in a set.
    counts["mean-shuffled"] = arr[1:33].mean(axis=0)
    for method, totals in r["scores"].items():
        verify(counts[method].sum(axis=0), totals)
    rng = np.random.default_rng(6805121)
    bootstrap = np.zeros((30000, 64), float)
    for k in range(4):
        bootstrap[:, k::4] = rng.multinomial(16, np.full(16, 1 / 16), size=30000)
    rows = r["comparisons"]
    assert len(rows) == 10
    num = np.column_stack([(counts[v["a"]] - counts[v["b"]])[:, v["endpoint"]] for v in rows])
    den = denominator[:, [v["endpoint"] for v in rows]]
    assert den.min() > 0
    cut, interval = bands(num.sum(0) / den.sum(0), (bootstrap @ num) / (bootstrap @ den), "linear")
    verify(cut, r["cut"])
    verify(interval, [v["values"] for v in rows])
    print("Generated paired months, 64 batches x 120 profiles x four variants")
    for method in r["scores"]:
        print(method, *counts[method].sum(0), "/", *denominator.sum(0))
    for v, z in zip(rows, interval, strict=True):
        print(["accuracy", "four"][v["endpoint"]], v["a"], "-", v["b"], *np.round(100 * z, 4))
    # Check all deletions of two questions, weighting the surviving sets equally.
    q = all_four.sum(axis=(1, 2))
    diff = q[ids.index("linked")] - q[1:33].mean(0)
    n = changed.sum((0, 1))
    keep = np.ones((153, 18), bool)
    pairs = np.asarray(np.triu_indices(18, 1)).T
    for k, pair in enumerate(pairs):
        keep[k, pair] = False
    value = keep @ diff / (keep @ n)
    assert value.min() > 0
    print("Minimum four-answer difference omitting any two questions (points)", round(100 * value.min(), 4))


if __name__ == "__main__":
    info = read()
    release(info)
    months(info)
    print("Checked 28 simultaneous intervals in two separate families.")
