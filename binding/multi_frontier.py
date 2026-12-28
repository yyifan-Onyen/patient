"""Exact finite-file envelopes for decision makers seeing one vote row.

Post hoc: computed after all public-diary analyses. This inspects outcomes to
derive oracle ceilings. It does not train, select or evaluate another model.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product

import numpy as np
from scipy.optimize import linprog, minimize

from . import multi_challenge as replay
from . import multi_model as md
from . import multi_quota as quota
from . import multi_report as result
from . import multi_table as published
from .assessment import identity
from .freeze import commit, hashof, load

CURVE = "0715a527f94f4101c98e3d2cc129dda4af83e9d8d2c7956ac3e1d6a36fc27bec"
EXTRA = "1d98cc11d237032b6feb987b2f63c73f2a28563354aaf91a34c3d072f2773f2c"


def edges(n):
    return sum(a * b for a, b in combinations(n, 2))


@lru_cache(None)
def independent(n):
    """Four independent affirm-or-correct draws, one per person and claim.

    Extreme points of the post-factorization problem select a single
    directed edge per claim. Mutual choices are a matching. Sort descending
    then take consecutive pairs, leaving the smallest weight alone if odd.
    """
    assert len(n) >= 2 and tuple(sorted(n, reverse=True)) == n and n[-1] > 0
    return Q(sum(n[k] * n[k + 1] for k in range(0, len(n) - 1, 2)), 16)


@lru_cache(None)
def answer(n):
    """Independent people, one answer sampled and cached per person.

    n is a decreasing list of positive label frequencies. A common
    probability vector maximizes sum_{i<j} n_i p_i n_j p_j. The first
    order solution is global by the reverse Cauchy inequality on the
    positive Lorentz cone (or ordinary Cauchy and a square).
    """
    assert len(n) >= 2 and tuple(sorted(n, reverse=True)) == n and n[-1] > 0
    active = len(n)
    while active >= 2:
        t = (active - 1) / sum(Q(1, i) for i in n[:active])
        if n[active - 1] > t:
            break
        active -= 1
    assert active >= 2 and all(w <= t for w in n[active:])
    x = [max(Q(0), 1 - t / w) for w in n]
    assert sum(x) == 1
    scale = 1 / sum(a / w for a, w in zip(x, n, strict=True))
    p = tuple(scale * a / w for a, w in zip(x, n, strict=True))
    assert sum(p) == 1 and min(p) >= 0
    u = [a * w for a, w in zip(p, n, strict=True)]
    best = edges(u)
    assert best == t * scale / 2
    # The directional derivative toward any category is nonpositive.
    for k, w in enumerate(n):
        assert w * (sum(u) - u[k]) <= 2 * best
        if p[k]:
            assert w * (sum(u) - u[k]) == 2 * best
    assert independent(n) <= best <= Q(edges(n), 4)
    return best, p


def selective(groups):
    """Largest expected count correct at every per-question quota.

    Each row can be retained fractionally (uniform random breaking of ties
    without using its hidden labels). For the optimal *allocation only*
    we use labels to compute each row's empirical purity.
    """
    order = sorted(groups, key=lambda n: Q(n[0], sum(n)), reverse=True)
    vals = np.repeat([n[0] / sum(n) for n in order], [sum(n) for n in order])
    assert np.all(np.diff(vals) <= 0)
    return vals.cumsum() / np.arange(1, len(vals) + 1)


def verify_small():
    """Check closed forms against discrete enumeration and numerical solves."""
    rng = np.random.default_rng(52276)
    count = 0
    for size in range(2, 5):
        for nn in combinations_with_replacement(range(1, 8), size):
            n = nn[::-1]
            k = range(size)
            best = max(
                sum(n[i] * n[j] for i, j in combinations(k, 2) if route[i] == j and route[j] == i)
                for route in product(*[[j for j in k if j != i] for i in k])
            )
            assert Q(best, 16) == independent(n)
            score, p = answer(n)
            w = np.array(n, dtype=float)
            mat = np.outer(w, w)
            np.fill_diagonal(mat, 0)
            computed = minimize(
                lambda a, mat=mat: -0.5 * a @ mat @ a,
                np.full(size, 1 / size),
                jac=lambda a, mat=mat: -(mat @ a),
                method="SLSQP",
                bounds=[(0, 1)] * size,
                constraints=[{"type": "eq", "fun": lambda a: a.sum() - 1, "jac": lambda a: np.ones_like(a)}],
                options={"ftol": 1.0e-11, "maxiter": 250},
            )
            assert abs(float(score) + computed.fun) < 3.0e-7
            np.testing.assert_allclose(np.array(p, float), computed.x, atol=2.0e-5)
            draw = rng.dirichlet(np.ones(size), 500)
            assert 0.5 * ((draw @ mat) * draw).sum(1).max() <= float(score) + 1.0e-10
            count += 1
    assert answer((1, 1))[0] == Q(1, 4)
    assert answer((20, 20, 10))[1] == (Q(1, 2), Q(1, 2), Q(0))
    assert answer((1, 1, 1))[0] == Q(1, 3)
    assert independent((1, 1, 1)) == Q(1, 16)
    assert independent((3, 3, 2, 1)) == Q(11, 16)
    for _ in range(10):
        gs = [tuple(sorted(g, reverse=True)) for g in rng.integers(1, 5, size=(4, 3)).tolist()]
        scores = selective(gs)
        size = [sum(g) for g in gs]
        weights = [-g[0] / sum(g) for g in gs]
        for total, v in enumerate(scores, 1):
            lp = linprog(weights, A_eq=[np.ones(4)], b_eq=[total], bounds=[(0, m) for m in size])
            assert lp.success and abs(lp.fun + total * v) < 1.0e-9
    print("Exact tests", count, "histograms")


def verify_actual(n):
    # Exhaust mutual choices in this exact group, not only small examples.
    k = range(len(n))
    best = max(
        sum(n[i] * n[j] for i, j in combinations(k, 2) if a[i] == j and a[j] == i)
        for a in product(*[[j for j in k if j != i] for i in k])
    )
    assert Q(best, 16) == independent(n)
    # Stationarity on each face of the simplex, solved separately as
    # a linear system. Every optimal distribution has an active face.
    m = np.array(n, dtype=float)
    a = np.outer(m, m)
    np.fill_diagonal(a, 0)
    candidates = []
    for degree in range(2, len(n) + 1):
        for ix in combinations(k, degree):
            matrix = a[np.ix_(ix, ix)]
            x = np.linalg.solve(matrix, np.ones(degree))
            if x.min() < -1.0e-10:
                continue
            p = x / x.sum()
            candidates.append(0.5 * p @ matrix @ p)
    np.testing.assert_allclose(max(candidates), float(answer(n)[0]), atol=1.0e-9, rtol=1.0e-10)


def evaluate(truth, source, ref, diary, route):
    winners = 0
    n = 0
    count = Counter()
    by_question = Counter()
    by_size = Counter()
    curves = []
    groups_by_size = Counter()
    for k, items in enumerate(source):
        for q in range(truth.shape[-1]):
            groups = defaultdict(Counter)
            for i, row in enumerate(items):
                groups[row[q]][int(truth[k, i, q])] += 1
            g = [tuple(sorted(hist.values(), reverse=True)) for hist in groups.values()]
            assert sum(sum(h) for h in g) == 120
            curves.append(selective(g))
            for h in g:
                winners += h[0]
                n += 1
                groups_by_size[len(h)] += 1
                if len(h) < 2:
                    continue
                count[h] += 1
                by_size[len(h)] += edges(h)
                by_question[q] += edges(h)
    assert list(ref["pairs"]) == [by_question[q] for q in range(18)]
    assert winners == round(ref["row_oracle"] * truth.size) and n == ref["row_groups"]
    for histogram in count:
        verify_actual(histogram)
    total = sum(freq * edges(h) for h, freq in count.items())
    assert total == sum(ref["pairs"])
    fresh = sum(freq * independent(h) for h, freq in count.items()) / int(total)
    common = sum(freq * answer(h)[0] for h, freq in count.items()) / int(total)
    a = np.mean(curves, axis=0)
    assert abs(a[-1] - winners / truth.size) < 1.0e-12
    gap = diary - a
    print(route, winners, n, dict(groups_by_size), "pairs", total, dict(by_size), flush=True)
    print("fresh", 100 * float(fresh), "answer", 100 * float(common), flush=True)
    print("oracle", [(k, round(100 * float(a[k - 1]), 4), round(100 * float(gap[k - 1]), 4)) for k in quota.CHECK])
    print("gap", float(gap.min()), float(gap.max()), sum(gap > 1.0e-10))
    return dict(
        winners=winners,
        groups=n,
        accuracy=a.tolist(),
        independent=str(fresh),
        cached=str(common),
        pairs=total,
        degree={str(j): int(by_size[j]) for j in range(2, 5)},
        counts=[
            dict(
                hist=h,
                groups=f,
                independent=str(independent(h)),
                cached=str(answer(h)[0]),
                policy=[str(v) for v in answer(h)[1]],
            )
            for h, f in sorted(count.items())
        ],
    )


def run():
    assert published.EXTRA == EXTRA
    ref = load(result.OUT / "pairs" / (EXTRA + ".json"))
    scores = load(quota.BASE / "curves.json")
    assert hashof(ref) == EXTRA and hashof(scores) == CURVE
    assert scores["plan"] == quota.register()
    y = result.targets()
    assert y.shape == (4, 120, 18)
    diary = np.asarray(scores["score"]["margin"][md.PRIMARY][:-1])
    assert len(diary) == 120
    out = {}
    for route in ("direct", "extracted"):
        out[route] = evaluate(y, replay.tables(route), ref["controls"][route], diary, route)
    body = dict(implementation=identity(__file__), curves=CURVE, ref=EXTRA, stats=out)
    commit(quota.BASE / "oracle" / (hashof(body) + ".json"), body)
    print(hashof(body))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("check", "compute"))
    a = p.parse_args()
    verify_small()
    if a.action == "compute":
        run()
