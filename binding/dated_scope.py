"""Post hoc question weighting and exclusions. Retain the first analysis intact.

Does the finding survive removal of lexical shortcuts or the questions with
the largest raw gains? The synthetic population, local fits and comparator
predictions are all unchanged. These intervals are descriptive.
"""

import numpy as np

from . import dated_cohort as env
from . import dated_predict as f
from . import dated_score as measure
from . import multi_source as d
from .freeze import commit, hashof, load

OTHER = (f.FIXED, f.HARD, f.SAME, f.TREES, f.REG, f.MIX)
TITLES = ("C2", "D1", "E1", "F1", "G2")
DIRECTION = ("E2", "G1")
TARGET = "35e1176dea11831659a5170aaeed7eef76b9bb4dea87738968d6bd2e23f095a9"
OUT = env.OUT / "scope.json"


def families():
    for q in range(d.NQ):
        yield "except " + d.QUESTIONS[q], [d.QUESTIONS[q]]
    yield "no title effects", TITLES
    yield "no E2 or G1", DIRECTION
    yield "both exclusions", (*TITLES, *DIRECTION)


def analyze():
    report = load(env.OUT / "metrics.json")
    assert hashof(report) == TARGET
    examples = [load(measure.ROOT / f"wave-{n}.json") for n in range(env.BATCHES)]
    assert all(r["stamp"]["receipts"] == report["receipts"] for r in examples)

    def array(label, field):
        return np.asarray([e["table"][label][field] for e in examples])

    total = array(f.LOCAL, "changed")
    success = array(f.LOCAL, "changed_success")
    assert np.array_equal(total.sum(0), report["synthetic"]["scores"][f.LOCAL]["questions"]["changed"])
    assert total.sum() == 57809 and success.sum() == 33332
    w = measure.weights()
    all_denom = w @ total
    assert np.all(all_denom > 0)
    titles = np.isin(d.QUESTIONS, TITLES)
    assert np.array_equal(success[:, ~titles], array(f.NOVEL, "changed_success")[:, ~titles])
    assert np.array_equal(success[:, ~titles], array(f.ANON, "changed_success")[:, ~titles])
    keys = []
    obs = []
    draws = []
    limits = {}
    for other in OTHER:
        assert np.array_equal(array(other, "changed"), total)
        raw = success - array(other, "changed_success")
        delta = raw.sum(0)
        changes = w @ raw
        full = delta.sum() / total.sum()
        expected = next(
            v
            for v in report["synthetic"]["tests"]["comparisons"]
            if v["left"] == f.LOCAL and v["right"] == other and v["metric"] == "four"
        )
        assert abs(full - expected["estimate"]) < 1.0e-12
        keys.append((f.LOCAL, other, "equal weight"))
        obs.append(np.mean(delta / total.sum(0)))
        draws.append(np.mean(changes / all_denom, axis=1))
        for description, removed in families():
            keep = ~np.isin(d.QUESTIONS, removed)
            keys.append((f.LOCAL, other, description))
            obs.append(delta[keep].sum() / total[:, keep].sum())
            draws.append(changes[:, keep].sum(1) / all_denom[:, keep].sum(1))
        # Fractional sensitivity to deleting any subset of questions.
        # Point estimates only. Enumerate all nonempty retained subsets.
        mask = np.arange(1, 1 << d.NQ, dtype=int)[:, None] & (1 << np.arange(d.NQ))
        keep = (mask > 0).astype(float)
        contrast = (keep @ delta) / (keep @ total.sum(0))
        sizes = keep.sum(1)
        worst = []
        for n in range(d.NQ, 0, -1):
            j = np.argmin(np.where(sizes == n, contrast, np.inf))
            worst.append(
                dict(removed=[k for k, v in zip(d.QUESTIONS, keep[j], strict=True) if not v], gap=float(contrast[j]))
            )
        limits[other] = worst
    tests = measure.adjusted(keys, np.array(obs), np.column_stack(draws))
    return dict(
        plan=report["version"],
        source=TARGET,
        label="post hoc",
        excluded=TITLES,
        counts=total.sum(0).tolist(),
        comparisons=tests,
        worst=limits,
    )


if __name__ == "__main__":
    x = analyze()
    commit(OUT, x)
    for name, row in x["worst"].items():
        bad = next((i for i, g in enumerate(row) if g["gap"] <= 0), None)
        print(name, bad, round(row[2]["gap"] * 100, 2), flush=True)
    for row in x["comparisons"]["comparisons"]:
        if row["metric"] not in ("equal weight", "no title effects", "both exclusions"):
            continue
        if row["right"] in (f.REG, f.MIX, f.HARD, f.TREES):
            print(row["right"], row["metric"], [round(t * 100, 3) for t in [row["estimate"], *row["interval"]]])
    print(hashof(x), flush=True)
