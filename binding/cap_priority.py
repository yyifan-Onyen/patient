"""Keep earlier repairs without querying the partner's proposed repair.

No outputs at a different input except the original witness queries are
needed. We test every integer cap on the recorded counterfactual graph.
"""

import argparse
import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import nested as n
from .assessment import identity
from .freeze import commit, hashof, load
from .involution import TOKEN
from .witness import BUDGETS, select

ANCHORS = (0, 4, 8, 16, 32, 64)
TOP = 64


@dataclass(frozen=True)
class Gate:
    start: int
    charge: int
    prediction: str


def priority(h, old, proposal, responses, anchor):
    """Any callable returning old words may answer the requests.

    At the delayed start time one can read all of them. No request to the
    editor at another history, and no consultation with a reference pair.
    """
    if old == proposal:
        assert not responses
        return Gate(0, 0, old)
    counts = Counter(w.lower() for w in TOKEN.findall(h.history))
    groups = Counter(counts[w] for w in h.candidates())
    floor = min(anchor, max(groups.values()) - 1)

    def start(w):
        return max(floor, groups[counts[w]] - 1)

    when = start(old)
    assert len(responses) <= when
    stop = any(k == a or start(a) < when for k, a in responses.items())
    return Gate(when, len(responses), old if stop else proposal)


def replay(observed, requested, gate, truth):
    """A value stays unchanged until the gate permits a single transition."""
    assert len(observed) == len(gate) == len(truth) == len(requested)
    starts = np.array([z.start for z in gate])
    count = np.array([z.charge for z in gate])
    old = np.array([x == g for x, g in zip(observed, truth, strict=True)])
    new = np.array([z.prediction == g for z, g in zip(gate, truth, strict=True)])
    permitted = np.arange(TOP + 1)[:, None] >= starts
    correct = np.where(permitted, new[None, :], old[None, :])
    joint = correct[:, ::2] & correct[:, 1::2]
    assert np.all(count <= starts) and starts.max() <= TOP
    assert all(z.prediction in (u, v) for z, u, v in zip(gate, observed, requested, strict=True))
    return joint, correct, (permitted * count[None, :]).sum(axis=1)


def record(joint, correct, spent):
    return dict(
        solved=joint.sum(axis=1).tolist(),
        hits=correct.sum(axis=1).tolist(),
        cost=spent.tolist(),
        hash=hashof(np.packbits(joint, axis=1).tolist()),
        losses=int((joint[:-1] & ~joint[1:]).sum()),
    )


def audit(b, arm, condition, previous):
    w = n.w
    samples, docs = w.inputs("test", condition)
    path = w.filename(b, "test", w.label(b, arm), condition)
    cert = w.destination("test", b, arm, condition)
    old = load(path)["rows"]
    refs = load(cert)
    stored = load(w.HERE / "reports" / "test.json")[f"{b}-{arm}-{condition}"]
    assert hashof(stored) == previous["source"]
    assert stored["parents"] == {str(p): identity(str(p)) for p in (path, cert)}
    answers = refs["edges"]
    triples = list(zip(docs, old, answers, strict=True))
    first = [r["plain"] for r in old]
    proposal = [r["transposed"] for r in old]
    basic = [Gate(len(t), len(t), select(x, t)) for _, x, t in triples]
    truth = [r["target"] for r in samples[::2]]
    baseline, rate, effort = replay(first, proposal, basic, truth)
    before = record(baseline, rate, effort)
    for i in BUDGETS:
        assert before["solved"][i] == previous["limits"][str(i)]["standard"]
        assert before["cost"][i] == previous["limits"][str(i)]["standard_cost"]
    result = dict(original=before)
    for a in ANCHORS:
        decisions = [priority(h, r["plain"], r["transposed"], z, a) for h, r, z in triples]
        joint, hits, paid = replay(first, proposal, decisions, truth)
        assert np.all(joint[:-1] <= joint[1:])
        assert np.array_equal(joint[a], baseline[a]) and np.array_equal(hits[a], rate[a])
        assert np.all(paid <= effort) and paid[a] == effort[a]
        if a == 0:
            assert np.array_equal(paid, effort)
        if a == TOP:
            for i in BUDGETS:
                assert joint[i].sum() == previous["limits"][str(i)]["synchronized"]
                assert paid[i] == previous["limits"][str(i)]["cost"]
        result[str(a)] = record(joint, hits, paid)
        result[str(a)].update(
            protected=int((joint[-1] & ~baseline[-1]).sum()), deferred=int((baseline[-1] & ~joint[-1]).sum())
        )
    print(
        b,
        arm,
        condition,
        "ordinary",
        previous["raw"],
        "off-grid losses",
        before["losses"],
        "at 8",
        *(result[v]["solved"][8] for v in ("original", "0", "8", "64")),
        "end",
        *(result[str(a)]["solved"][-1] for a in ANCHORS),
        flush=True,
    )
    return result


def enumerate_tests():
    # At one end of a potentially correct pair the correct target costs t.
    # The two candidate classes need not have the same size if one answer
    # is wrong. Every other witness or earlier risk may independently veto.
    checked = 0
    for a in range(7):
        for charges in itertools.product(range(1, 7), range(7), range(7)):
            target, x, y = charges
            for valid in itertools.product((False, True), repeat=6):
                old0, old1, new0, new1, other0, other1 = valid
                if (old0 and x != target) or (old1 and y != target):
                    continue
                u, v = max(x, a), max(y, a)
                permit0 = not other0 and (not old0 or (not old1 and u <= v))
                permit1 = not other1 and (not old1 or (not old0 and v <= u))
                last = old0 and old1
                for cap in range(7):
                    first = new0 if cap >= u and permit0 else old0
                    second = new1 if cap >= v and permit1 else old1
                    assert not last or (first and second)
                    last = first and second
                checked += 1
    print("checked", checked, "paired transition patterns")
    return checked


def report():
    prev = load(n.ROOT / "comparison.json")
    assert prev["code"] == identity(n.__file__) and prev["scope"] == hashof(n.w.fingerprint())
    all_rows = {}
    for code, r in prev["results"].items():
        b, arm, c = code.split("-")
        all_rows[code] = audit(int(b), arm, c, r)
    tests = enumerate_tests()
    out = dict(source=hashof(prev), code=identity(__file__), results=all_rows, examples=tests)
    commit(n.ROOT / "priority.json", out)
    print(hashof(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "report"))
    a = p.parse_args()
    if a.mode == "check":
        enumerate_tests()
    else:
        report()
