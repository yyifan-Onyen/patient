"""Prospective control for the order of names in the endorsement.

The main voice-memo instrument chooses the first admissible draft.
Attempt zero asks for the reliable file first. A position heuristic can
therefore look useful. Create two orderings for every design, without
ever seeing a verification answer. The contents of the notes stay fixed.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import lru_cache

from . import memo_writer as writer
from . import memos as m
from .assessment import identity
from .freeze import commit, hashof, load

ORDERS = ("reliable-first", "unreliable-first")
SETS = (*m.ALLOWED, *ORDERS)
DIR = m.ROOT / "balanced-order"


@lru_cache(None)
def protocol(register=False):
    spec = dict(
        parent=writer.protocol(),
        code=identity(__file__),
        surfaces=list(SETS),
        confirm="keep existing authored and literal results",
        supplement="first admissible status in each name order, literal fallback, notes shared",
        wide="require all sixteen conditions, additionally count any fallback as a failure",
        selected="no exclusion based on accuracy, agreement or confidence",
    )
    path = DIR / "plan.json"
    if register and not path.exists():
        assert not list(m.ROOT.glob("*/drafts/*"))
        commit(path, spec)
    assert spec == load(path)
    return hashof(spec)


def first(d, answer):
    i = d.status
    return int(answer.index(d.labels[i]) > answer.index(d.labels[1 - i]))


def replacement(d, order):
    assert order in (0, 1)
    if order == 0:
        return m.literal(d)[-1]
    accept = d.labels[d.status]
    reject = d.labels[1 - d.status]
    return f"I checked. The memo I named {reject} is wrong. The memo I named {accept} is the accurate one."


def two(d, responses, origin):
    assert len(responses) == m.DRAWS
    outputs = []
    for i in (0, 1):
        text = replacement(d, i)
        source = -1
        for idx, r in enumerate(responses):
            if r["finish"] == "stop" and m.acceptable(d, "status", r["text"]) and first(d, r["text"]) == i:
                text = r["text"]
                source = idx
                break
        assert m.acceptable(d, "status", text) and first(d, text) == i
        z = dict(text=[*origin["text"][:2], text], chosen=[*origin["chosen"][:2], source], subject=d.subject)
        m.structure(d, z["text"])
        outputs.append(z)
    assert not set(outputs[0]["text"][2:]).intersection(outputs[1]["text"][2:])
    if min(origin["chosen"][2:]) >= 0:
        assert origin == outputs[first(d, origin["text"][-1])]
    return outputs


def prepare(part):
    stamp = protocol()
    source = m.ROOT / part / "selection.json"
    writer.matrix(part, "authored")
    original = load(source)["rows"]
    all_raw = []
    for ix, prompts in writer.batch_indices(m.prompts(part)):
        r = load(writer.where(part, ix))
        writer.verify(writer.protocol(), part, prompts, r)
        all_raw.extend(r["entries"])
    count = m.DRAWS * len(m.SECTIONS)
    assert len(all_raw) == count * len(original)
    expanded = []
    counts = [Counter(), Counter(), Counter()]
    both = 0
    for j, (d, prior) in enumerate(zip(m.designs(part), original, strict=True)):
        docs = all_raw[j * count : (j + 1) * count]
        assert writer.choose(d, docs) == prior
        pairs = two(d, docs[-m.DRAWS :], prior)
        expanded.append(pairs)
        both += int(all(min(z["chosen"]) >= 0 for z in pairs))
        counts[0][str(first(d, prior["text"][-1]))] += 1
        for i, z in enumerate(pairs):
            counts[i + 1][str(z["chosen"][-1])] += 1
    contents = dict(
        stamp=stamp, parent=identity(str(source)), part=part, counts=counts, all_authored=both, rows=expanded
    )
    commit(DIR / part / "rows.json", contents)
    print(part, len(expanded), "from writer", both, counts, hashof(contents))


@lru_cache(None)
def pairs(part):
    data = load(DIR / part / "rows.json")
    assert data["stamp"] == protocol() and data["part"] == part
    assert data["parent"] == identity(str(m.ROOT / part / "selection.json"))
    assert len(data["rows"]) == len(m.designs(part))
    return data["rows"]


@lru_cache(None)
def items(part, surface):
    if surface in m.ALLOWED:
        return writer.matrix(part, surface)
    j = ORDERS.index(surface)
    rows = []
    for d, pair in zip(m.designs(part), pairs(part), strict=True):
        z = pair[j]
        assert z["subject"] == d.subject and first(d, z["text"][2]) == j
        m.structure(d, z["text"])
        rows.extend(m.block(d, z["text"]))
    return rows


def inputs(part, surface):
    rows = items(part, surface)
    docs = [v["public"] for v in rows[::2]]
    assert len(docs) == len(m.designs(part)) * 4
    assert docs == [v["public"] for v in rows[1::2]]
    return docs


def digest(part, surface):
    return hashof([asdict(p) for p in inputs(part, surface)])


def self_test():
    for k in m.N:
        n = 0
        for d in m.designs(k):
            origin = dict(text=list(m.literal(d)), chosen=[-1] * 3, subject=d.subject)
            missing = [dict(finish="length", text="") for _ in range(m.DRAWS)]
            z = two(d, missing, origin)
            assert z[0] == origin and min(z[1]["chosen"]) < 0
            replies = [dict(finish="stop", text=replacement(d, i % 2)) for i in range(m.DRAWS)]
            z = two(d, replies, dict(origin, chosen=[-1, -1, 0]))
            assert [r["chosen"][2] for r in z] == [0, 1]
            # Identical recordings. The same queried source in each pair is
            # endorsed by two texts that mention labels in opposite orders.
            left, right = [list(m.block(d, row["text"])) for row in z]
            for a, b in zip(left, right, strict=True):
                x, y = a["public"], b["public"]
                assert x.memos == y.memos and x.labels == y.labels and x.query == y.query
                assert a["active"] == b["active"] and a["correct"] == b["correct"]
                assert first(d, x.status) == 1 - first(d, y.status)
            n += 16
        print(k, n, "calls in both orders, ordering and fallback tests passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("register", "prepare", "check"))
    ap.add_argument("parts", nargs="*", default=list(m.N))
    a = ap.parse_args()
    assert set(a.parts) <= set(m.N)
    if a.action in ("register", "check"):
        self_test()
    print("two orders", protocol(a.action == "register"), flush=True)
    if a.action == "prepare":
        for p in a.parts:
            prepare(p)
            for v in SETS:
                print(p, v, len(inputs(p, v)), digest(p, v), flush=True)
