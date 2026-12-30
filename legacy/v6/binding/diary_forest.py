"""Two tree comparators for the same per-question design matrices.

No label or statistic from a query matrix enters training. CART splits
maximize the drop in weighted Gini impurity. We use the full sample and
uniform thresholds for extremely randomized trees, bootstrap resampling
and all midpoints for random forests. Ties use the sampled feature order.
"""

from dataclasses import dataclass
from time import monotonic

import numpy as np

from . import multi_daily as daily
from . import multi_kernel as kernel
from . import multi_model as model
from . import multi_source as data


@dataclass(frozen=True)
class Tree:
    col: np.ndarray
    cut: np.ndarray
    child: np.ndarray
    dist: np.ndarray

    def apply(self, query):
        ix = np.zeros(len(query), int)
        for _ in range(len(self.col)):
            moving = self.child[ix] >= 0
            if not moving.any():
                return self.dist[ix]
            state = ix[moving]
            go_right = query[moving, self.col[state]] > self.cut[state]
            ix[moving] = self.child[state] + go_right
        raise AssertionError("Unreachable leaf")


def purity(c):
    return (c * c).sum(-1) / np.maximum(1, c.sum(-1))


def split(x, y, n, pool, generator, extra):
    """Return the locally optimal split, or None when the node is constant."""
    low = x.min(0)
    high = x.max(0)
    candidates = np.flatnonzero(high > low)
    if not len(candidates):
        return None
    cols = generator.choice(candidates, min(pool, len(candidates)), replace=False)
    features = x[:, cols].T
    if extra:
        thresholds = low[cols] + generator.random(len(cols)) * (high[cols] - low[cols])
        thresholds = np.minimum(thresholds, np.nextafter(high[cols], low[cols]))
        left = (features <= thresholds[:, None]) @ y
        reward = purity(left) + purity(n - left)
        j = int(np.argmax(reward))
        return int(cols[j]), float(thresholds[j])
    rank = np.argsort(features, axis=1)
    values = np.take_along_axis(features, rank, axis=1)
    left = np.cumsum(y[rank[:, :-1]], axis=1)
    reward = purity(left) + purity(n - left)
    distinct = values[:, :-1] < values[:, 1:]
    j, k = np.unravel_index(np.argmax(np.where(distinct, reward, -np.inf)), reward.shape)
    a, b = values[j, k : k + 2]
    cut = (a + b) / 2.0
    return int(cols[j]), float(cut if a <= cut < b else a)


def fit_tree(x, y, generator, extra=True, pool=None):
    """One-hot training targets. Leaves report unsmoothed proportions."""
    if pool is None:
        pool = int(np.sqrt(x.shape[1]))
    assert pool >= 1 and x.ndim == y.ndim == 2 and len(y) == len(x) > 0
    start = np.arange(len(x)) if extra else generator.integers(len(x), size=len(x))
    pending = [start]
    max_nodes = 2 * len(x) - 1
    col, child = np.full((2, max_nodes), -1, int)
    cut = np.zeros(max_nodes)
    dist = np.zeros((max_nodes, y.shape[1]))
    j = 0
    while j < len(pending):
        rows = pending[j]
        assert len(rows)
        labels = y[rows]
        counts = labels.sum(0)
        dist[j] = counts / len(rows)
        if np.count_nonzero(counts) > 1:
            # Keep splitting on a zero-gain tie, which can reveal interactions.
            node = split(x[rows], labels, counts, pool, generator, extra)
            if node is not None:
                col[j], cut[j] = node
                left = x[rows, col[j]] <= cut[j]
                child[j] = len(pending)
                pending.extend([rows[left], rows[~left]])
        j += 1
    return Tree(*(v[:j].copy() for v in (col, cut, child, dist)))


def fit(xs, y, extra, trees=160, seed=437):
    assert len(xs) == data.NQ and all(len(a) == len(y) for a in xs)
    truths = kernel.labels(y)
    bundles = []
    for j, a in enumerate(xs):
        random = np.random.default_rng([seed, 11 if extra else 12, j])
        bundles.append(tuple(fit_tree(a, truths[:, j], random, extra) for _ in range(trees)))
    return bundles


def apply(trees, us):
    cols = []
    for col, u in zip(trees, us, strict=True):
        cols.append(np.mean([t.apply(u) for t in col], axis=0))
    p = np.stack(cols, axis=1)
    model.margin(p)
    return p


def train_dev(s, extra, trees, linked):
    k = model.PRIMARY if linked else model.MARGINAL
    x, u = daily.tables(*(model.diary_sets(daily.cards(s, part), k) for part in ("train", "dev")), linked)
    _, y = data.public(s, "train")
    start = monotonic()
    forest = fit(x, y, extra, trees)
    pred = apply(forest, u)
    truth = data.public(s, "dev")[1]
    hit = pred.argmax(-1) == truth
    brier = ((pred - kernel.labels(truth)) ** 2).sum(-1)
    print(
        "ET" if extra else "RF",
        k,
        s,
        round(monotonic() - start, 2),
        int(hit.sum()),
        int(hit.size),
        round(100 * hit.mean(), 2),
        round(brier.mean(), 5),
        hit.sum(0).tolist(),
        flush=True,
    )


def test():
    from itertools import product

    random = np.random.default_rng(20261228)
    for n in (3, 9, 25, 58):
        for _ in range(30):
            x = random.integers(-4, 5, size=(n, 4)).astype(float)
            y = np.eye(4)[random.integers(4, size=n)]
            counts = y.sum(0)
            if counts.max() == n:
                continue
            col, cut = split(x, y, counts, x.shape[1], random, False)
            left = x[:, col] <= cut
            observed = purity(y[left].sum(0)) + purity(y[~left].sum(0))
            brute = []
            for c in x.T:
                for threshold in np.unique(c)[:-1]:
                    lo, hi = y[c <= threshold], y[c > threshold]
                    brute.append(len(lo) * np.sum(lo.mean(0) ** 2) + len(hi) * np.sum(hi.mean(0) ** 2))
            assert np.isclose(observed, max(brute))
            tree = fit_tree(x, y, random)
            expected = np.array([y[np.all(x == z, axis=1)].mean(0) for z in x])
            np.testing.assert_allclose(tree.apply(x), expected)
    x = np.array(list(product([0.0, 1.0], repeat=4)))
    y = np.eye(2)[(x.sum(1) % 2).astype(int)]
    for _ in range(16):
        np.testing.assert_equal(fit_tree(x, y, random).apply(x), y)
    rare = np.nextafter(1.0, 2.0)
    x = np.array([[1.0], [rare]] * 4)
    y = np.tile(np.eye(2), (4, 1))
    for _ in range(20):
        np.testing.assert_equal(fit_tree(x, y, random).apply(x), y)
    print("CART midpoint optima, ties, parity and adjacent floats pass")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("test", "dev"))
    p.add_argument("--seed", choices=data.SEEDS)
    p.add_argument("--trees", type=int, default=160)
    a = p.parse_args()
    if a.mode == "test":
        test()
    else:
        assert a.seed and a.trees > 0
        for linked in (True, False):
            for extra in (True, False):
                train_dev(a.seed, extra, a.trees, linked)
