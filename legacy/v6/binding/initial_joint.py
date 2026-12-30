"""Joint uncertainty over training slot selection at a fixed frozen reader.

For one failure, any selected index other than the failure has zero score.
Condition on the 11 pre-existing schedules per size. Only the diagnostic draws
are random in these bounds. Keep the initial pilot and its wider bounds.
"""

import math
from collections import Counter

from .assessment import TRIALS, K
from .coupled import opportunity
from .freeze import commit, hashof, load
from .initial_value import EFFECTS, ROOT, compute, diagnostic, interval, schedules
from .task import cases


def complete_probability(p):
    return math.prod(p)


def scored(p, k):
    res = []
    for j, x in enumerate(p):
        w = (1 - x) * math.prod(q for i, q in enumerate(p) if i != j)
        h = 1 - x**k - (1 - x) ** k
        res.append((w, w * h))
    return res


def weighted_range(vectors, weights, which, n, tail=0.05 / 32):
    assert which in (0, 1) and len(vectors) == len(weights) and all(x >= 0 for x in weights)
    max_g = [max(weights[i : i + 4]) for i in range(0, len(weights), 4)]
    val = math.fsum(u[which] * w for u, w in zip(vectors, weights, strict=True))
    s = math.fsum(max_g)
    if not s:
        return [0.0, 0.0, 0.0]
    count = n // (1 if which == 0 else K + 1)
    effective = count * s / max(max_g)
    assert val <= s + 1.0e-13
    lwr, upr = interval(min(1.0, val / s), effective, tail)
    assert s * lwr - 1.0e-13 <= val <= s * upr + 1.0e-13
    return [val, s * lwr, s * upr]


def estimate(vectors, weights, n):
    results = {}
    for k, term in enumerate(EFFECTS[:2]):
        pair = weights["paired"]
        shuffle = weights["shuffle"]
        pos = [max(0.0, a - c) for a, c in zip(pair, shuffle, strict=True)]
        neg = [max(0.0, c - a) for a, c in zip(pair, shuffle, strict=True)]
        x, y, w, v = [weighted_range(vectors, row, k, n) for row in (pair, shuffle, pos, neg)]
        delta = [x[0] - y[0], w[1] - v[2], w[2] - v[1]]
        assert math.isclose(w[0] - v[0], delta[0], abs_tol=1e-12)
        results[term] = dict(paired=x, shuffle=y, positive=w, negative=v, difference=delta)
    return results


def verify_order():
    # At survey size eight with the current smoothing, the two posterior
    # priorities must rank all within-episode cells in the same order.
    from itertools import combinations_with_replacement

    count = 0
    for samples in combinations_with_replacement(range(K + 1), 4):
        m = [(1 + j) / (2 + K) for j in samples]
        a = [opportunity(x, K, 1) * math.prod(m[j] for j in range(4) if j != i) for i, x in enumerate(samples)]
        base = [v[0] for v in scored(m, K)]
        for i in range(1, 4):
            if samples[i] == samples[i - 1]:
                assert all(math.isclose(z[i], z[i - 1]) for z in (a, base))
            else:
                assert all(z[i] < z[i - 1] for z in (a, base))
        count += 1
    assert count == 495
    return count


def run(b):
    pilot = load(ROOT / f"diagnosis-{b}.json")
    rows = cases("train")
    info, _, files = diagnostic(b, rows)
    assert files == pilot["files"]
    values = compute(info)
    details = {t: dict(schedules(b, t, rows)) for t in TRIALS}
    assert hashof(details) == pilot["hash"]
    weights = {}
    for method in ("paired", "shuffle"):
        counts = Counter(i for t in TRIALS for i in details[t][method])
        assert sum(counts.values()) == 4608
        weights[method] = [counts[i] / 4608 for i in range(len(values))]
    density = []
    for i in range(0, len(info), 4):
        group = info[i : i + 4]
        j = complete_probability([y["train"] / y["n"] for y in group])
        assert max(v[1] for v in values[i : i + 4]) <= K * j + 1e-15
        density.append(j)
    estimates = estimate(values, weights, min(y["n"] for y in info))
    for term, r in estimates.items():
        for m in weights:
            assert abs(r[m][0] - pilot["probabilities"][m]["average"][term]) < 1e-12
    for term, r in estimates.items():
        print(
            b,
            term,
            {k: [round(1000 * y, 4) for y in v] for k, v in r.items() if k in ("paired", "shuffle", "difference")},
        )
    commit(
        ROOT / f"sharing-{b}.json",
        dict(
            size=b,
            setup=hashof(pilot),
            result=estimates,
            posterior=verify_order(),
            joint_nonzero=sum(x > 0 for x in density),
            joint_mean=sum(density) / len(density),
        ),
    )


if __name__ == "__main__":
    assert __debug__
    for size in (4, 8):
        run(size)
