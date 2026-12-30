"""Alternative groupings, self-pairing, and randomized link controls.

The original held-out score has already been seen. This follow-up uses
the same training observations, regularization and optimization. A
self-pair can apply even if no other history's identity is known. A
matching may inspect training scores only, never held-out material.
"""

import argparse
import itertools
import time
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from . import qk_study as q
from .assessment import identity
from .freeze import commit, hashof, load
from .sample import seed

ROOT = q.ROOT / "alternative"
COUNT = 32
METHODS = ("self", "self-all", "aligned", "similar", "opposite")
OTHERS = tuple(f"shuffle-{i}" for i in range(COUNT))


def prototype(b, t):
    docs = q.reader.documents("train", "main")
    raw, info = q.reader.inspect(b, q.BACKEND, "train", "main", docs)
    lens = np.asarray(info["lengths"])
    ev = q.fit.certified(b, t, docs)
    weights, rep = q.pilot.fitted(q.pilot.PILOT, q.BACKEND, b, t, q.MAIN)
    assert rep["tag"]["survey"] == ev.metadata
    assert rep["tag"]["observation"] == info["sha"]
    data = q.fit.design(q.fit.view(raw, q.MAIN), lens, ev)
    return data, lens, ev, weights, rep


def mask(links):
    counts = np.bincount(links)
    assert set(counts) <= {1, 2}
    return counts[links]


def self_loss(w, x, owners, repeat, reg):
    scores = x @ w
    top = np.zeros(len(repeat))
    np.maximum.at(top, owners, scores)
    numer = np.exp(scores - top[owners])
    denom = np.exp(-top) + repeat * np.bincount(owners, weights=numer, minlength=len(repeat))
    cost = ((top + np.log(denom)) / repeat).sum() + 0.5 * reg * (w @ w)
    grad = x.T @ (numer / denom[owners]) + reg * w
    return cost, grad


def self_fit(data, reps):
    x, owners, scale = data
    res = minimize(
        self_loss,
        np.zeros(x.shape[1]),
        args=(x, owners, reps, q.fit.REG),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1200, ftol=1.0e-11, gtol=1.0e-6, maxcor=24),
    )
    assert res.success and np.max(abs(res.jac)) < 0.005
    return res.x / scale, dict(
        loss=float(res.fun),
        iterations=int(res.nit),
        linf=float(np.max(abs(res.jac))),
        scale=scale,
        reg=q.fit.REG,
        groups=hashof(reps.tolist()),
    )


def controls(data, ev, lens, b, t, independent):
    x, owner, scale = data
    # Difficulty as assessed by a single ordinary fit, and the gradient
    # direction at initialization for each labeled history.
    labels = x @ (independent * scale)
    loga = np.array([np.logaddexp.reduce(v) for v in np.split(labels, np.cumsum(np.bincount(owner))[:-1])])
    gradients = np.add.reduceat(x, np.flatnonzero(np.r_[True, np.diff(owner) > 0]), axis=0)
    gradients /= np.maximum(np.linalg.norm(gradients, axis=1, keepdims=True), 1e-12)
    assert len(loga) == len(ev.ids) == len(gradients)
    index = {y: i for i, y in enumerate(ev.ids.tolist())}
    sets = defaultdict(list)
    for a, z in ev.pairs:
        assert lens[a] == lens[z]
        sets[lens[a]].append((index[a], index[z]))
    control = q.fit.grouping(ev, lens, "linked", t)
    counts = mask(control)
    out = {}
    for name in (*METHODS[2:], *OTHERS):
        rng = np.random.default_rng(seed("qk-alternative-v1", b, t, name))
        groups = [[index[i]] for (i,) in ev.single]
        for _, pool in sorted(sets.items()):
            left, right = np.asarray(pool).T
            if name.startswith("shuffle"):
                v = rng.permutation(len(pool))
                g, h = v, np.roll(v, -1)
            else:
                if name == "aligned":
                    costs = -(gradients[left] @ gradients[right].T)
                else:
                    costs = np.logaddexp(0, np.logaddexp(loga[left, None], loga[right][None, :]))
                    if name == "opposite":
                        costs *= -1
                np.fill_diagonal(costs, np.inf)
                g, h = linear_sum_assignment(costs)
            assert np.all(g != h)
            groups.extend(zip(left[g], right[h], strict=True))
        assert sum(map(len, groups)) == len(ev.ids)
        mapping = np.full(len(ev.ids), -1)
        for i, y in enumerate(groups):
            mapping[list(y)] = i
        assert min(mapping) == 0 and np.array_equal(mask(mapping), counts)
        assert all(mapping[index[i]] != mapping[index[j]] for i, j in ev.pairs)
        out[name] = mapping
    return counts, out


def difference(x, y):
    # x and y are log odds sums. The excess over two half self-pairs
    # equals log cosh of half the difference of their log denominators.
    u, v = np.logaddexp(0, x + np.log(2)), np.logaddexp(0, y + np.log(2))
    w = (u - v) / 2
    return np.logaddexp(w, -w) - np.log(2)


def imbalance(data, w, g):
    x, owners, scale = data
    value = x @ (w * scale)
    loga = np.logaddexp.reduceat(value, np.flatnonzero(np.r_[True, np.diff(owners) > 0]))
    count = mask(g)
    order = np.argsort(g)[count[np.argsort(g)] == 2].reshape(-1, 2)
    i, j = order.T
    assert np.array_equal(g[i], g[j])
    excess = difference(loga[i], loga[j])
    assert excess.min() >= -1.0e-10
    raw = q.fit.loss(w * scale, x, g[owners], len(np.unique(g)), 0)[0]
    base = self_loss(w * scale, x, owners, count, 0)[0]
    assert abs(excess.sum() - (raw - base)) < 1.0e-8
    return dict(raw=float(raw), self=float(base), penalty=float(excess.sum()), mean=float(excess.mean()))


def fit(b, t):
    stamp = q.check()
    data, lens, ev, model, rep = prototype(b, t)
    reps, alternatives = controls(data, ev, lens, b, t, model["individual"])
    groups = {k: q.fit.grouping(ev, lens, k, t) for k in ("linked", "shuffle")}
    names = (*METHODS, *OTHERS)
    start = time.monotonic()
    for j, name in enumerate(names):
        path = ROOT / "params" / str(b) / str(t) / f"{name}.json"
        header = dict(size=b, trial=t, arm=name, plan=stamp, record=hashof(rep), code=identity(__file__))
        if path.exists():
            assert load(path)["header"] == header
            continue
        if name.startswith("self"):
            repeat = np.full(len(reps), 2) if name == "self-all" else reps
            w, stats = self_fit(data, repeat)
        else:
            w, stats = q.fit.solve(data, alternatives[name], name)
        extra = {k: imbalance(data, w, g) for k, g in groups.items()} if name in METHODS else {}
        out = dict(header=header, summary=stats, weights=w.tolist(), costs=extra)
        commit(path, out)
        if name in METHODS or (j - len(METHODS) + 1) % 8 == 0:
            print("fit", b, t, name, "elapsed", round(time.monotonic() - start, 1), flush=True)
    original = {name: {k: imbalance(data, w, g) for k, g in groups.items()} for name, w in model.items()}
    commit(ROOT / "original" / f"{b}-{t}.json", dict(code=identity(__file__), source=hashof(rep), values=original))
    print("imbalance", b, t, original["individual"], flush=True)


def test():
    rng = np.random.default_rng(15716)
    x = rng.standard_normal((30, 21))
    owners = np.repeat(range(6), 5)
    reps = np.array([2, 1, 1, 2, 2, 2])
    g = np.array([0, 1, 2, 0, 3, 3])
    assert np.array_equal(mask(g), reps)
    for _ in range(40):
        w = rng.standard_normal(21)
        y = rng.standard_normal(21)
        func, grad = self_loss(w, x, owners, reps, q.fit.REG)
        approx = (
            self_loss(w + 1.0e-5 * y, x, owners, reps, q.fit.REG)[0]
            - self_loss(w - 1.0e-5 * y, x, owners, reps, q.fit.REG)[0]
        ) / (2.0e-5)
        assert abs(grad @ y - approx) < 1.0e-6
        copies = np.repeat(np.arange(30), reps[owners])
        actual = q.fit.loss(w, x[copies], owners[copies], 6, 0)[0]
        alone = q.fit.loss(w, x[reps[owners] == 1], owners[reps[owners] == 1], 6, 0)[0]
        assert abs(func - 0.5 * (actual + alone) - 0.5 * q.fit.REG * (w @ w)) < 1e-9
        imbalance((x, owners, 1), w, g)
    print("self loss, derivatives and exact Jensen gap passed", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("test", "fit"))
    cli.add_argument("--sizes", nargs="+", type=int, choices=q.SIZES, default=q.SIZES)
    cli.add_argument("--trials", nargs="+", type=int, choices=q.TRIALS, default=q.TRIALS)
    opt = cli.parse_args()
    if opt.mode == "test":
        test()
    else:
        for b, t in itertools.product(opt.sizes, opt.trials):
            fit(b, t)
