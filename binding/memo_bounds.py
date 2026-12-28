"""Supplementary KL tail inversion, conditional on development value pairs."""

import argparse
from functools import cache
from itertools import combinations, product
from math import comb, exp, log, log1p, prod

import numpy as np
from scipy.special import rel_entr

from . import memo_bound_plan as protocol
from . import memo_display as base
from .assessment import identity
from .freeze import commit, hashof, load

core = protocol.core
alt = protocol.alt


def kl(x, y):
    assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
    if x == y:
        return 0.0
    if y in (0.0, 1.0):
        return float("inf")
    if x == 0.0:
        return -log1p(-y)
    if x == 1.0:
        return -log(y)
    return x * (log(x) - log(y)) + (1.0 - x) * (log1p(-x) - log1p(-y))


@cache
def invert(count, n):
    assert n > 0 and 0 <= count <= n
    q = count / n

    def boundary(side):
        if q == side:
            return side
        outside = side
        inside = q
        for _ in range(66):
            mid = 0.5 * (inside + outside)
            if kl(q, mid) * n <= protocol.LOG:
                inside = mid
            else:
                outside = mid
        return outside

    lo, hi = boundary(0.0), boundary(1.0)
    assert 0.0 <= lo <= q <= hi <= 1.0
    return lo, hi


def contrast(win, loss, n):
    assert min(win, loss) >= 0 and win + loss <= n
    wl, wu = invert(win, n)
    ll, lu = invert(loss, n)
    return [wl - lu, wu - ll]


def attributes():
    # The unordered pair count is conditional on the earlier random sample.
    m = core.m
    people = m.designs("test")
    assert {len(x[0].split()) for x in m.BANK.values()} == {24}
    for field in m.FAMILIES:
        out = []
        for part in ("dev", "test"):
            v = [frozenset(d.values[:2]) for d in m.designs(part) if d.family == field]
            assert len(v) == len(set(v)) == m.N[part]
            out.append(set(v))
        assert out[0].isdisjoint(out[1])
        assert comb(24, 2) - len(out[0]) == 256 and len(out[1]) == 160
    assert len(people) == 640


def check():
    attributes()
    n = 640
    for i in range(n + 1):
        a, b = invert(i, n)
        x = i / n
        if i > 0:
            assert a > 0
            assert abs(n * sum(rel_entr([x, 1 - x], [a, 1.0 - a])) - protocol.LOG) < 1.0e-8
            assert a > invert(i - 1, n)[0] and b > invert(i - 1, n)[1]
        np.testing.assert_allclose([a, b], 1.0 - np.array(invert(n - i, n)[::-1]), atol=1.0e-12)
        np.testing.assert_allclose(contrast(i, 0, n), np.negative(contrast(0, i, n)[::-1]), atol=1.0e-11)
    # Verify the finite-population MGF inequality on every subset in small cases.
    for m in (3, 5, 8):
        for t in (-2.4, -0.8, 1.0, 1.2):
            for j in range(1, m + 1):
                probs = [(k + 0.5) / m for k in range(m)]
                a = [1.0 - p + p * exp(t) for p in probs]
                actual = sum(prod(group) for group in combinations(a, j)) / comb(m, j)
                assert actual <= (sum(a) / m) ** j + 1.0e-8
    np.testing.assert_allclose(invert(0, n), [0, 1.0 - exp(-protocol.LOG / n)], atol=1.0e-12)
    print("All 641 boundaries, endpoints, swaps and finite population examples verified", invert(0, n))


def estimate(kind):
    tag = protocol.verify()
    attributes()
    part = "test"
    written = {}
    if kind == "initial":
        doc, raw = base.records(part)
        base.validate(part, doc, raw)
        labels = core.policy.MEASURES
        matrix = {(b, k): base.flags(raw[b, "word"], k) for b, k in product(core.study.SIZES, labels)}
        contrasts = doc["contrasts"]
        source = hashof(doc)
    else:
        raw, marks = alt.load_all(part)
        doc = load(alt.ROOT / part / "contrasts.json")
        assert doc["source"] == marks and doc["plan"] == alt.registration()
        labels = tuple(alt.PAIRS)
        matrix = {(b, k): raw[b][k] for b, k in product(core.study.SIZES, labels)}
        contrasts = doc["result"]["contrasts"]
        source = hashof(doc)
    assert len(matrix) == 4 and len(contrasts) == 40
    records = {}
    for v in contrasts:
        b, k, c = v["size"], v["endpoint"], v["control"]
        m = matrix[b, k]
        primary = m[:, core.met.METHODS.index(core.met.PRIMARY)]
        key = f"{b}/{k}"
        # Python sum on np.int8 can wrap at 128. Check the count against
        # the independently accumulated family totals and a list of Python ints.
        assert primary.shape == (640,) and np.isin(primary, (0, 1)).all()
        n = int(np.count_nonzero(primary))
        assert n == sum(primary.tolist()) == primary.sum(dtype=np.int64)
        if kind == "initial":
            stats = raw[b, "word"]["stats"][k]
        else:
            stats = load(alt.ROOT / part / f"{b}.json")["summary"][k]
        ref = stats["rates"][core.met.PRIMARY]
        assert n == ref["n"] == sum(ref["family"].values())
        record = dict(n=n, interval=list(invert(n, 640)))
        assert written.setdefault(key, record) == record
        change = primary - m[:, core.met.METHODS.index(c)]
        assert v["wins"] == int(sum(change == 1)) and v["losses"] == int(sum(change == -1))
        ci = contrast(v["wins"], v["losses"], 640)
        records[key + "/" + c] = dict(wins=v["wins"], losses=v["losses"], delta=v["avg"], interval=ci)
        assert ci[0] <= v["avg"] <= ci[1]
    assert (len(records), len(written)) == (40, 4)
    result = dict(plan=tag, script=identity(__file__), kind=kind, input=source, rates=written, compared=records)
    commit(protocol.ROOT / "checked" / kind / (hashof(result) + ".json"), result)
    for k, r in written.items():
        print(k, r)
    print(kind, len(records), sum(r["interval"][0] > 0 for r in records.values()), hashof(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope", choices=("check", "initial", "prefix"))
    action = p.parse_args().scope
    if action == "check":
        check()
    else:
        estimate(action)
