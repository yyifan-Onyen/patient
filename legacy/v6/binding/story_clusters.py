"""Sensitivity of the two-read closed-choice contrast to shared vocabulary."""

import itertools
from collections import Counter, defaultdict

import numpy as np

from . import story
from . import story_eval as study
from .assessment import identity
from .freeze import commit, hashof, load


def exact(sums):
    """Two-sided sign-flip tail with integer group totals."""
    weights = Counter({0: 1})
    for count in sums:
        new = Counter()
        for k, n in weights.items():
            new[k + count] += n
            new[k - count] += n
        weights = new
    assert sum(weights.values()) == 2 ** len(sums)
    return sum(n for i, n in weights.items() if abs(i) >= abs(sum(sums))) / sum(weights.values())


def record(b):
    data = story.corpus()
    path = study.DEST / f"frozen-{b}.json"
    run = load(path)
    assert run["identity"]["study"] == hashof(study.register())
    r = run["closed"]["predictions"]
    assert len(r) == 2 * len(data) == 262
    by = defaultdict(list)
    for j, e in enumerate(data):
        assert e.turns[0].options == e.turns[1].options
        ok = {k: int(all(r[2 * j + i][k] == a for i, a in enumerate(e.correct))) for k in study.CLOSED}
        by[e.turns[0].options].append(ok["exchange"] - ok["orders"])
    n = np.array(list(map(len, by.values())))
    sums = np.array(list(map(sum, by.values())))
    assert len(n) == 54
    vals = list(itertools.chain.from_iterable(by.values()))
    rng = np.random.default_rng(6128)
    sample = rng.integers(0, len(n), size=(20000, len(n)))
    runs = sums[sample].sum(axis=1) / n[sample].sum(axis=1)
    leave = (sums.sum() - sums) / (n.sum() - n)
    doc = dict(
        source=identity(str(path)),
        groups=len(n),
        n=len(vals),
        gain=vals.count(1),
        loss=vals.count(-1),
        contrast=sum(vals) / len(vals),
        equal=float((sums / n).mean()),
        lo=float(np.quantile(runs, 0.025)),
        hi=float(np.quantile(runs, 0.975)),
        least=float(leave.min()),
        greatest=float(leave.max()),
        p=exact(sums.tolist()),
        n_discordant=int((sums != 0).sum()),
    )
    print(b, {k: v for k, v in doc.items() if k != "source"})
    return doc


if __name__ == "__main__":
    for seq in ([1, 1, 1], [-1, 2, -3, -2, 0, 1], [-3, 0, 0, 3], [1, 2, -2]):
        z = [sum(a * b for a, b in zip(seq, s, strict=True)) for s in itertools.product((-1, 1), repeat=len(seq))]
        assert exact(seq) == sum(abs(x) >= abs(sum(seq)) for x in z) / len(z)
    commit(study.DEST / "cluster-check.json", dict(code=identity(__file__), rows={str(b): record(b) for b in (4, 8)}))
