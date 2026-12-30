"""Exact classification aggregation with the source as the unit of inference."""

import argparse
import itertools
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from . import aside as corpus
from . import aside_ceiling as ceiling
from . import aside_engine as reader
from . import aside_solve as rules
from .assessment import identity
from .freeze import commit, hashof, load

METHODS = rules.MODELS
FAMILY = tuple(itertools.product(corpus.SIZES, rules.COMPARISONS))
INDEX = METHODS.index(rules.PRIMARY)
PASSES = 20000
SEED = 9241157
ROOT = corpus.ROOT / "tables"


def canonical(item):
    v = item.visible
    mapping = [v.canonical().index(k) for k in v.words]
    assert tuple(mapping) in corpus.PERMS
    return np.array([[mapping[j] for j in target] for target in item.target])


def summary(paths):
    # Each row has shape (methods, two wordings, six changes, two files,
    # three roles). Collapse inside sources before any comparison.
    a = np.stack(paths, axis=0)
    assert a.shape[1:] == (len(METHODS), 2, 6, 2, 3) and a.dtype == bool
    valid = a.all(axis=(-1, -2))
    success = valid.all(axis=(-1, -2))
    one = valid.all(axis=-1).sum(axis=-1)
    raw = valid.sum(axis=(-1, -2))
    steps = a.sum(axis=(-1, -2, -3, -4))
    assert (success == (raw == 12)).all()
    assert (success == (one == 2)).all()
    assert (success == (steps == 72)).all()
    for m in rules.ORDER + rules.COHERENT:
        j = METHODS.index(m)
        assert (a[:, j, :, :1] == a[:, j]).all()
    for m in rules.ORDER:
        assert not success[:, METHODS.index(m)].any()
    return dict(complete=success.tolist(), wordings=one.tolist(), correct=raw.tolist(), answers=steps.tolist())


def recover(scores, group):
    rows = []
    for item, y in zip(group.versions, scores, strict=True):
        base = canonical(item)
        predictions = rules.reader(item.visible, y)
        assert predictions.shape == (len(METHODS), 6, 2, 3)
        cells = predictions == base
        # Independent check. Put the chosen values back on the surface
        # and derive the labels of the same named roles from the original.
        for j, perm in enumerate(corpus.PERMS):
            chosen = np.asarray(perm)[predictions[:, j]]
            assert np.array_equal(chosen == np.asarray(ceiling.truth(item, perm)), cells[:, j])
        rows.append(cells)
    return np.stack(rows, axis=1)


def score(b, part, stamp):
    designs = corpus.designs(part)
    ceiling.check(designs)
    flags = []
    files = {}
    wall = 0.0
    counts = Counter()
    for file, terms, public in reader.partitions(part, b, reader.setup()):
        assert len(flags) == terms["start"] and len(public) == 2 * terms["count"]
        payload = load(file)
        data = reader.validate(payload, terms)
        files[file.name] = identity(str(file))
        counts.update(payload["work"])
        wall += payload["wall"]
        for j in range(0, len(data), 2):
            g = designs[len(flags)]
            assert tuple(public[j : j + 2]) == tuple(y.visible for y in g.versions)
            flags.append(recover(data[j : j + 2], g))
    assert len(flags) == len(designs)
    arrays = summary(flags)
    report = dict(
        size=b,
        part=part,
        plan=stamp,
        models=list(METHODS),
        keys=[r.key for r in designs],
        raw=files,
        work=dict(counts),
        seconds=wall,
        metrics=arrays,
    )
    commit(ROOT / part / f"{b}.json", report)
    print(part, b, hashof(report), "full solves by rule")
    successes = np.asarray(arrays["complete"], dtype=int)
    for m, p in zip(METHODS, successes.sum(axis=0), strict=True):
        print(m, p)


def simultaneous(matrix, groups, simulations, seed):
    # Equal groups over the fresh sample. Resample within domain and
    # construction pair, retaining all systems for the sampled source.
    assert set(np.unique(matrix)) <= {-1, 0, 1}
    n, len_p = matrix.shape
    rng = np.random.default_rng(seed)
    dist = np.zeros((simulations, len_p))
    covered = []
    for group in sorted(set(groups)):
        idx = [i for i, g in enumerate(groups) if g == group]
        covered.extend(idx)
        freq = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=simulations)
        dist += freq @ matrix[idx] / n
    assert sorted(covered) == list(range(n))
    mean = matrix.mean(axis=0)
    sd = dist.std(axis=0, ddof=1)
    variable = np.ptp(dist, axis=0) > 1.0e-10
    z = abs(dist[:, variable] - mean[variable]) / sd[variable]
    q = float(np.quantile(z.max(axis=1, initial=0.0), 0.95, method="higher"))
    radius = float(np.sqrt(2 * np.log(2 * len_p / 0.05) / n))
    return q, sd, variable, radius


def contrast(part, stamp):
    source = {}
    successes = {}
    designs = corpus.designs(part)
    for b in corpus.SIZES:
        data = load(ROOT / part / f"{b}.json")
        assert (data["plan"], data["size"], data["part"]) == (stamp, b, part)
        assert data["keys"] == [r.key for r in designs]
        assert data["models"] == list(METHODS)
        mat = np.asarray(data["metrics"]["complete"], dtype=np.int64)
        assert mat.shape == (len(designs), len(METHODS)) and np.isin(mat, [0, 1]).all()
        successes[b] = mat
        source[str(b)] = hashof(data)
    x = np.stack([successes[b][:, INDEX] - successes[b][:, METHODS.index(m)] for b, m in FAMILY], axis=1)
    assert x.shape == (len(designs), 32)
    groups = [(d.family, *d.shapes) if part == "new" else (d.family,) for d in designs]
    cells = Counter(groups)
    assert len(cells) == (64 if part == "new" else 4) and len(set(cells.values())) == 1
    q, sd, variable, radius = simultaneous(x, groups, PASSES, SEED)
    table = []
    for j, (b, m) in enumerate(FAMILY):
        col = x[:, j]
        gain, loss = int((col == 1).sum()), int((col == -1).sum())
        pvalue = float(binomtest(gain, gain + loss, 0.5).pvalue) if gain + loss else 1.0
        value = float(col.mean())
        ci = [max(-1.0, value - q * sd[j]), min(1.0, value + q * sd[j])] if variable[j] else None
        table.append(
            dict(
                size=b,
                control=m,
                wins=gain,
                losses=loss,
                mean=value,
                p=pvalue,
                interval=ci,
                bounded=[max(-1.0, value - radius), min(1.0, value + radius)],
            )
        )
    sorted_rows = sorted(table, key=lambda d: d["p"])
    last = 0.0
    for i, d in enumerate(sorted_rows):
        d["holm"] = min(1.0, max(last, (len(FAMILY) - i) * d["p"]))
        last = d["holm"]
    result = dict(
        part=part,
        plan=stamp,
        source=source,
        n=len(x),
        width=radius,
        cutoff=q,
        draws=PASSES,
        seed=SEED,
        comparisons=table,
    )
    commit(ROOT / part / "comparisons.json", result)
    print(part, hashof(result), sum(v["holm"] < 0.05 and v["mean"] > 0 for v in table))


def replay_tests():
    rows = []
    rng = np.random.default_rng(448215)
    for d in corpus.designs("dev"):
        a = rng.uniform(-23.0, -1.0, (2, 6, 2, 2, 3, 3))
        rows.append(recover(a, d))
        # Simulate a perfect reader. Change the lexical rendering, reverse
        # the conditioning direction, inject row and column nuisance scores.
        for i, item in enumerate(d.versions):
            for j, k in enumerate(corpus.PERMS):
                truth = np.eye(3)[np.asarray(ceiling.truth(item, k))]
                good = truth * 10.0 - 20.0 + rng.uniform(-0.2, 0.0, (2, 3, 3))
                a[i, j, 0] = good
                a[i, j, 1] = good.swapaxes(-1, -2)
        solved = recover(a, d)
        assert all(solved[ord_].all() for ord_, n in enumerate(METHODS) if n not in rules.ORDER)
    summary(rows)
    ceiling.check(corpus.designs("dev"))
    rules.checks()
    print("Individual and collective answers verified", len(rows), len(FAMILY))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("score", "compare", "test"))
    parser.add_argument("--part", choices=corpus.N)
    parser.add_argument("--size", type=int, choices=corpus.SIZES)
    args = parser.parse_args()
    if args.action == "test":
        replay_tests()
    else:
        from . import aside_plan

        assert args.part
        registered = aside_plan.verify()
        if args.action == "score":
            assert args.size
            score(args.size, args.part, registered)
        else:
            contrast(args.part, registered)
