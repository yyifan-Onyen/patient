"""Sensitivity to extraneous mentions without recognizing distractor syntax.

A true value occurs r >= 1 times in its exchangeable context, and zero
or one further times outside that context. A second version knows r = 1.
"""

import argparse
from itertools import product
from statistics import mean

from . import mic
from .assessment import identity
from .freeze import commit, hashof, load
from .mic_report import get
from .protect_turn import counts
from .transpose import eligible

PLACE = mic.ROOT / "noise-bound"


def admissible(total, allowance=1, exact=None):
    """Attainable clean counts of a possible assignment under bounded noise."""
    return {m for m in range(max(1, total - allowance), total + 1) if exact is None or m == exact}


def keep(a, b, allowance=1, exact=None):
    return bool(admissible(a, allowance, exact) & admissible(b, allowance, exact))


def unit():
    n = 0
    for a, b, k, r in product(range(9), range(9), range(4), (None, 1, 2, 3)):
        truth = any(
            a == m + i and b == m + j and (r is None or m == r)
            for m, i, j in product(range(1, 9), range(k + 1), range(k + 1))
        )
        assert keep(a, b, k, r) == truth
        if r is None:
            assert truth == (a > 0 and b > 0 and abs(a - b) <= k)
        if r == 1:
            assert truth == (1 <= a <= 1 + k and 1 <= b <= 1 + k)
        n += 1
    return n


def rules(h, x, z, y):
    freq = counts(h.history)
    return [z if keep(freq[x], freq[z], 1, m) else y for m in (None, 1)]


def entry(part, b, m, c, design):
    out = get(part, b, m, c, design)
    record = load(mic.dest(part, m, c))
    rows, texts, words = mic.make(part, c)
    assert record["tag"]["model"] == eligible(b, part, [m])[m]
    values = {"unit": [], "known": []}
    for i, (h, x, index) in enumerate(zip(texts, words, record["indices"], strict=True)):
        standard = record["main"]["rows"][i // 2]
        p = index["statement"]
        edit = (standard if p == -1 else record["extra"][p])["transposed"]
        z = standard["plain"]
        left, right = rules(h, x, z, edit)
        r = rows[i]
        assert rules(h, x, r["target"], edit) == [r["target"]] * 2
        for key, w in (("unit", left), ("known", right)):
            if z != w:
                assert z not in r["choices"] and z != x
            values[key].append(int(w == r["target"]))
    answer = dict(out["outcomes"])
    for name, hits in values.items():
        g = [int(all(hits[i : i + 4])) for i in range(0, len(hits), 4)]
        assert all(a >= v for a, v in zip(g, out["groups"]["plain"], strict=True))
        answer[name] = dict(
            joint=mean(g),
            correct=sum(g),
            lost=0,
            turns_lost=0,
            hit=mean(hits),
            gained=sum(g) - answer["plain"]["correct"],
            ideal_losses=0,
            ideal_turn_losses=0,
        )
        out["groups"][name] = g
    return dict(outcomes=answer, groups=out["groups"], source=out["key"], record=hashof(record))


def design():
    previous = mic.design()
    z = dict(
        parent=previous, extra=identity("binding/mic_interval.py"), check=unit(), allowance=1, common_count=[None, 1]
    )
    commit(PLACE / "design.json", z)
    print("Tolerant", hashof(z), flush=True)
    return previous


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("register", "dev", "test"))
    t = a.parse_args().part
    parent = design()
    if t != "register":
        for size in mic.SIZES:
            for name in mic.arm(size):
                for c in mic.CONDITIONS:
                    data = entry(t, size, name, c, parent)
                    commit(PLACE / t / name / (c + ".json"), data)
                    print(name, c, *[v["correct"] for v in data["outcomes"].values()])
