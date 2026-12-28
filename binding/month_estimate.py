"""Whole-person counts for the new-month replication.

Rows are restored after prediction. Calendar permutations are scored
individually before averaging. Simultaneous uncertainty is over batches
of generated profiles conditional on the public training sets.
"""

from collections import OrderedDict

import numpy as np

from . import month_cohort as env
from . import month_reader as run
from . import multi_model as model
from . import multi_plan as base
from . import multi_source as d

RNG = 6805121
K = 30000
GROUPS = ("accuracy", "four", "stable", "all_sets", "flip", "invariant", "same_vote", "correct_kept", "kept")
READER = (model.PRIMARY, model.MARGINAL, base.PERMUTED, run.GRID, run.DS)


def tests():
    return [(m, b, q) for q in GROUPS[:2] for m, b in [*((model.PRIMARY, b) for b in READER[1:]), (run.GRID, run.DS)]]


def conditions(y, grid):
    assert y.ndim == 4 and y.shape[1:3] == (2, 2)
    assert grid.shape[:-1] == y.shape
    steady = y[:, :, 0] == y[:, :, 1]
    stable = steady.all(1)
    swapped = y[:, 0, 0] != y[:, 1, 0]
    flip = y[:, 0] != y[:, 1]
    fixed = (grid[:, 0] == grid[:, 1]).all(-1)
    return dict(
        four=stable & swapped,
        stable=stable & ~swapped,
        all_sets=np.ones_like(stable),
        flip=flip,
        invariant=~flip,
        same_vote=flip & fixed,
    )


def counts(y, z, call, mask):
    assert z.shape == call.shape == y.shape and call.dtype == bool
    ok = z == y
    pair = ok.all(1)
    all_cells = pair.all(1)
    pairs = OrderedDict()
    pairs["accuracy"] = (int(ok.sum()), ok.size)
    for key, keep in mask.items():
        joint = all_cells if key in ("four", "stable", "all_sets") else pair
        assert joint.shape == keep.shape
        pairs[key] = (int((joint & keep).sum()), int(keep.sum()))
    pairs["correct_kept"] = (int((ok & call).sum()), int(call.sum()))
    pairs["kept"] = (int(call.sum()), call.size)
    assert tuple(pairs) == GROUPS
    return np.asarray(list(pairs.values()), float)


def scores(y, grid, outputs, inv):
    masks = conditions(y, grid)
    assert np.array_equal(np.sort(inv), np.arange(y.size // y.shape[-1]))

    def read(arr):
        return np.asarray(arr)[inv].reshape(y.shape)

    data = {m: counts(y, read(z["pred"]), read(z["keep"]), masks) for m, z in outputs.items()}
    data[base.PERMUTED] = np.mean([data[m] for m in model.random_maps()], axis=0)
    a = np.stack([data[m] for m in READER])
    assert (a[:, :, 0] <= a[:, :, 1]).all()
    assert np.unique(a[:, :-2, 1], axis=0).shape[0] == 1
    return a


def weights():
    assert env.BATCHES % len(d.SEEDS) == 0
    arr = np.zeros((K, env.BATCHES), float)
    rng = np.random.default_rng(RNG)
    for seed in d.SEEDS:
        rows = [b for b in range(env.BATCHES) if env.fit(b) == seed]
        n = len(rows)
        arr[:, rows] = rng.multinomial(n, np.ones(n) / n, size=K)
        assert np.all(arr[:, rows].sum(1) == n)
    return arr


def compare(a):
    assert a.shape == (env.BATCHES, len(READER), len(GROUPS), 2)
    assert np.all(a >= 0)
    assert np.all(a[:, :, 0, 1] == np.prod(env.DIMS))
    w = weights()
    effects = tests()
    xx = []
    each = []
    for left, right, q in effects:
        g = GROUPS.index(q)
        first = a[:, READER.index(left), g]
        second = a[:, READER.index(right), g]
        assert np.array_equal(first[:, 1], second[:, 1]) and first[:, 1].min() > 0
        diff = first[:, 0] - second[:, 0]
        xx.append((w @ diff) / (w @ first[:, 1]))
        each.append(diff.sum() / first[:, 1].sum())
    point = np.array(each)
    samples = np.array(xx).T
    sd = samples.std(axis=0, ddof=1)
    use = sd > 1.0e-12
    if use.any():
        stat = np.max(np.abs((samples[:, use] - point[use]) / sd[use]), axis=1)
        cv = float(np.quantile(stat, 0.95))
    else:
        cv = None
    details = []
    for (m, b, key), g, se, u in zip(effects, point, sd, use, strict=True):
        interval = [float(g - se * cv), float(g + se * cv)] if u else None
        details.append(dict(method=m, comparison=b, endpoint=key, point=float(g), interval=interval, sd=float(se)))

    # Descriptive rates pool all selected records, including across maps.
    def describe(block):
        return {
            m: {
                q: dict(num=float(a), den=float(n), rate=float(a / n) if n else None)
                for q, (a, n) in zip(GROUPS, panel, strict=True)
            }
            for m, panel in zip(READER, block.sum(0), strict=True)
        }

    return dict(
        critical=cv,
        comparisons=details,
        overall=describe(a),
        separate={s: describe(a[i :: len(d.SEEDS)]) for i, s in enumerate(d.SEEDS)},
    )


def selfcheck():
    rng = np.random.default_rng(6118)
    y = rng.integers(0, np.asarray(d.WIDTHS), size=(17, 2, 2, 18))
    y[..., 1:4] = y[:, :, :1, 1:4]
    y[:, :, :, 0] = 0
    grid = rng.integers(-1, 4, size=(*y.shape, 5))
    grid[:, 1, :, [1]] = grid[:, 0, :, [1]]
    call = rng.random(y.shape) > 0.3
    pred = np.where(rng.random(y.shape) > 0.2, y, 0)
    mask = conditions(y, grid)
    direct = counts(y, pred, call, mask)
    by_hand = {name: [0, 0] for name in GROUPS}

    def add(q, r):
        by_hand[q][0] += int(r)
        by_hand[q][1] += 1

    for i, q in np.ndindex(len(y), 18):
        good = []
        change = []
        for v in (0, 1):
            row = []
            for e in (0, 1):
                k = i, e, v, q
                right = y[k] == pred[k]
                row.append(right)
                add("accuracy", right)
                add("kept", call[k])
                if call[k]:
                    add("correct_kept", right)
            flip = y[i, 0, v, q] != y[i, 1, v, q]
            add("flip" if flip else "invariant", all(row))
            if flip and np.array_equal(grid[i, 0, v, q], grid[i, 1, v, q]):
                add("same_vote", all(row))
            good += row
            change.append(flip)
        add("all_sets", all(good))
        if all(y[i, e, 0, q] == y[i, e, 1, q] for e in (0, 1)):
            assert change[0] == change[1]
            add("four" if change[0] else "stable", all(good))
    np.testing.assert_array_equal(direct, list(by_hand.values()))
    perm = rng.permutation(len(y) * 4)
    v = run.doc(pred.reshape(-1, 18)[perm], call.reshape(-1, 18)[perm])
    grouped = scores(y, grid, {m: v for m in run.ARMS}, np.argsort(perm))
    assert np.all(grouped == direct) and len(tests()) == 10
    test = rng.random((env.BATCHES, len(READER), len(GROUPS), 2))
    test[..., 1] = np.prod(env.DIMS)
    test[..., 0] = np.rint(test[..., 0] * test[..., 1])
    out = compare(test)
    assert 1.95 < out["critical"] < 4.5
    for x in out["comparisons"]:
        v, q = x["method"], x["endpoint"]
        assert abs(x["point"] - (out["overall"][v][q]["rate"] - out["overall"][x["comparison"]][q]["rate"])) < 1.0e-8
    print("Tested table, restored order, denominators, 10 contrasts and 30000 clustered resamples.")


if __name__ == "__main__":
    selfcheck()
