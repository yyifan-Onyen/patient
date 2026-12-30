"""A cap can preserve the base reader yet lose a newly repaired pair.

Reanalysis prompted by an observed regression across two caps. Nothing
here changes the predeclared base comparison or the cached interventions.
"""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from . import witness_report as w
from .assessment import identity
from .freeze import commit, hashof, load
from .involution import TOKEN

ROOT = w.HERE / "cap-audit"
PAPER = Path("docs/paper/binding")


def threshold(h):
    """The smallest threshold uniform across classes of possible true words."""
    counts = Counter(word.lower() for word in TOKEN.findall(h.history))
    pool = Counter(counts[z] for z in h.candidates())
    return max(pool.values()) - 1


def admissible(frequencies, tau):
    """Necessary and sufficient when admission uses the old word's multiplicity."""
    assert set(frequencies) == set(tau) and all(tau[k] >= n - 1 for k, n in frequencies.items())
    return all(max(0, tau[k]) <= min(tau.values()) for k, n in frequencies.items() if n >= 2)


def local(h, row, alternatives, cap):
    # Keep this function independent of all evaluation records and labels.
    if threshold(h) > cap:
        return row["plain"], 0
    assert len(alternatives) <= cap
    return w.select(row, alternatives), len(alternatives)


def exhaustive():
    """Independent enumeration over small exchange components.

    Two coordinates per active class, exchanging labels in exactly that class.
    For any fixed starting history and exchange we need enumerate only the two
    proposed updates at its endpoints. Other proposals cannot affect this pair.
    """
    summaries = []
    for sizes in ((2, 1), (1, 2), (2, 2), (2, 1, 1)):
        index = [k for k, n in enumerate(sizes) for _ in range(n)]
        alphabet = range(len(index))
        classes = [k for k, n in enumerate(sizes) if n == 2]
        alt = {k: [z for z in alphabet if index[z] == k] for k in classes}
        edge = {c: 2**i for i, c in enumerate(classes)}
        neighbor = {a: b for k in classes for a, b in itertools.permutations(alt[k])}
        states = range(2 ** len(classes))
        rules = np.asarray(list(itertools.product(alphabet, repeat=len(states))))
        locks = np.zeros_like(rules, dtype=bool)
        for h in states:
            for a, b in neighbor.items():
                locks[:, h] |= (rules[:, h] == a) & (rules[:, h ^ edge[index[a]]] == b)
        tabs = 0
        findings = 0
        pairs = 0
        for tau in itertools.product(*(range(n - 1, 3) for n in sizes)):
            expect = admissible(dict(enumerate(sizes)), dict(enumerate(tau)))
            times = np.take(np.asarray(tau)[index], rules)
            lost = False
            for h in states:
                for a, b in neighbor.items():
                    other = h ^ edge[index[a]]
                    base = (rules[:, h] == a) & (rules[:, other] == b)
                    # Joint successes only depend on whether the proposed
                    # word equals the local target for each endpoint.
                    for x, y in itertools.product([False, True], repeat=2):
                        prior = base
                        for cap in range(3):
                            both = np.where(locks[:, h] | (times[:, h] > cap), rules[:, h] == a, x) & np.where(
                                locks[:, other] | (times[:, other] > cap), rules[:, other] == b, y
                            )
                            assert (base <= both).all()
                            if (prior & ~both).any():
                                lost = True
                            prior = both
                        pairs += len(rules)
            assert expect == (not lost), (sizes, tau)
            tabs += 1
            findings += int(lost)
        print(sizes, tabs, findings, pairs, flush=True)
        summaries.append(dict(sizes=list(sizes), tables=tabs, violations=findings, tests=pairs))
    return summaries


def audit(part, b, arm, c, d):
    name = w.label(b, arm)
    origin = w.filename(b, part, name, c)
    check = w.destination(part, b, arm, c)
    assert d["parents"] == {str(p): identity(str(p)) for p in (origin, check)}
    prior = load(origin)["rows"]
    tests = load(check)["edges"]
    rows, docs = w.inputs(part, c)
    candidates = [threshold(h) for h in docs]
    assert candidates[::2] == candidates[1::2] and len(docs) == 2 * len(d["cases"])
    assert len(prior) == len(tests) == len(docs)
    all_costs = np.array(list(map(len, tests)))
    np.testing.assert_array_less(all_costs, np.array(candidates) + 1)
    outcomes = {}
    counts = {"local": [], "shared": []}
    raw0 = np.array([u["ordinary_joint"] for u in d["cases"]])
    final = np.array([u["checked_joint"] for u in d["cases"]])
    for cap in w.BUDGETS:
        observed, spent = zip(*(local(h, p, z, cap) for h, p, z in zip(docs, prior, tests, strict=True)), strict=True)
        correct = np.asarray([a == r["target"] for a, r in zip(observed, rows[::2], strict=True)])
        hits = correct[::2] & correct[1::2]
        original = np.asarray([u[f"limit_{cap}_joint"] for u in d["cases"]], dtype=bool)
        earlier = [w.select(p, z, cap) for p, z in zip(prior, tests, strict=True)]
        check0 = np.asarray([a == r["target"] for a, r in zip(earlier, rows[::2], strict=True)])
        assert np.array_equal(original, check0[::2] & check0[1::2])
        assert all(x <= cap for x in spent)
        assert np.array_equal(hits, np.where(np.array(candidates[::2]) <= cap, final, raw0))
        total = int(all_costs[all_costs <= cap].sum())
        assert total == d["capped"][str(cap)] and sum(spent) <= total
        counts["local"].append(original)
        counts["shared"].append(hits)
        outcomes[str(cap)] = dict(
            standard=int(original.sum()),
            synchronized=int(hits.sum()),
            cost=sum(spent),
            standard_cost=total,
            absolute=hashof(observed),
            hits=hashof(hits.tolist()),
        )
    lost = {}
    for key, v in counts.items():
        x = np.asarray(v, dtype=np.int16)
        assert (x >= raw0).all() and np.array_equal(x[-1], final)
        lost[key] = [
            (int(t), int(i), int(all_costs[2 * i]), int(all_costs[2 * i + 1]))
            for t, i in zip(*np.nonzero(np.diff(x, axis=0) < 0), strict=True)
        ]
    assert not lost["shared"]
    a = d["avg"]
    ci = d["effects"]["checked-ordinary-joint"]
    assert ci["degraded"] == 0 and ci["improved"] == int(sum(final) - sum(raw0))
    n = len(d["cases"])
    print(
        b,
        arm,
        c,
        "lost",
        lost["local"],
        "gained",
        ci["improved"],
        "at 16",
        outcomes["16"]["synchronized"] - int(sum(raw0)),
        "cost",
        round(outcomes["16"]["cost"] / (2 * n), 2),
        round(d["queries_per_history"], 2),
        flush=True,
    )
    return dict(
        n=n,
        raw=int(sum(raw0)),
        final=int(sum(final)),
        per_word=a["checked_hit"] - a["ordinary_hit"],
        effects=ci,
        limits=outcomes,
        extra=int(all_costs.sum()),
        worst=int(max(candidates)),
        lost=lost,
        source=hashof(d),
    )


def report():
    study = w.fingerprint()
    receipt = load(w.HERE / "receipt.json")
    assert receipt["scope"] == hashof(study)
    data = load(w.HERE / "reports" / "test.json")
    assert set(data) == set(receipt["files"])
    out = {}
    for b, arm, c in itertools.product(w.SIZES, w.PARTITIONS, w.CONDITIONS):
        code = f"{b}-{arm}-{c}"
        r = data[code]
        assert receipt["files"][code] == r["parents"]
        out[code] = audit("test", b, arm, c, r)
    tests = exhaustive()
    doc = dict(results=out, scope=hashof(study), receipt=hashof(receipt), code=identity(__file__), tests=tests)
    commit(ROOT / "comparison.json", doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "report"))
    a = p.parse_args()
    if a.mode == "check":
        exhaustive()
    else:
        print(hashof(report()))
