"""Post-development parser revision. No new program is fitted.

The unrelated change pair asks whether filtering whose statement was
heard is sufficient to decide what a correction applies to. The answer
can be negative even for a reader that solves all clean examples.
"""

import argparse
from collections import Counter
from statistics import mean

from .assessment import identity
from .freeze import commit, hashof, load, verified
from .relative_path import recover
from .route_eval import CONDITIONS, TITLE, check, infer, item, policies, scope
from .route_fit import ROOT, public, public_plan
from .task import cases

NAME = "relative-reading"
EXTRA = {
    "unrelated-neutral": "Separately, I kept the order of two unrelated appointments. It is unrelated to this record.",
    "unrelated-flip": "Separately, I reversed the order of two unrelated appointments. It is unrelated to this record.",
}
READERS = ("grammar", "selected", "relative", "local")


def full(history, cond, i):
    if cond in EXTRA:
        msg = EXTRA[cond]
        return f"{msg} {history}" if i % 2 else f"{history} {msg}"
    return item(history, cond, i)


def solve(history, turn, rule):
    d = {k: infer(history, turn, rule, k) for k in ("grammar", "selected")}
    for k in ("relative", "local"):
        d[k] = recover(history, turn, k == "local").predict(rule)
    return d


def changed(program):
    basis, table = public_plan()
    qs, cells = public()
    change = {}
    for local in (False, True):
        diffs = Counter()
        for q, c in zip(qs, cells, strict=True):
            doc = recover(q.history, q.turn, local)
            for k, rule in enumerate(basis):
                if doc.predict(rule) != c.possible[c.row ^ table[c.group][k]]:
                    diffs[k] += 1
        assert diffs[basis.index(program)] == 0
        change[str(local)] = {str(basis[j]): diffs[j] for j in range(len(basis))}
    return change


def report(part, rule):
    if part == "test":
        verified(blocks=("core",))
    prev = load(ROOT / f"{TITLE}-{part}.json")
    data = {}
    for cond in ("main",) if part == "train" else (*CONDITIONS, *EXTRA):
        rows = cases(part, paraphrase=cond == "paraphrase")
        guesses = [solve(full(r["history"], cond, i // 4), r["turn"], rule) for i, r in enumerate(rows)]
        data[cond] = {}
        assert len(rows) and not len(rows) % 4
        for k in READERS:
            results = [d[k] for d in guesses]
            if k in ("grammar", "selected") and cond in prev:
                assert hashof(results) == prev[cond]["methods"][k]["predictions"]
            scores = [check(r, z) for r, z in zip(rows, results, strict=True)]
            gs = []
            for a in range(0, len(rows), 4):
                y = results[a : a + 4]
                g = scores[a : a + 4]
                r = rows[a]
                assert all(u["group"] == r["group"] for u in rows[a : a + 4])
                gs.append(
                    dict(
                        group=r["group"],
                        source=r["source"],
                        level=r["level"],
                        ok=int(all(t["hit"] for t in g)),
                        hits=sum(t["hit"] for t in g),
                        outside=sum(t["outside"] for t in g),
                        empty=sum(v is None for v in y),
                        consistent=int(y[0] == y[1] and y[2] == y[3] and y[0] != y[2] and None not in y),
                    )
                )
            data[cond][k] = dict(
                n=len(gs),
                correct=sum(g["ok"] for g in gs),
                joint=mean(g["ok"] for g in gs),
                predictions=hashof(results),
                episodes=gs,
            )
        print(part, cond, len(gs), {k: d["correct"] for k, d in data[cond].items()}, flush=True)
    commit(ROOT / f"{NAME}-{part}.json", data)


def register():
    pred = scope()
    commit(ROOT / f"{TITLE}.json", pred)
    chosen = set(policies())
    assert len(chosen) == 1
    rule = next(iter(chosen))
    spec = dict(
        previous=hashof(pred),
        code={n: identity(f"binding/{n}.py") for n in ("route_revision", "relative_path", "involution")},
        extra=EXTRA,
        readers=READERS,
        behavior=changed(rule),
        inherited=rule,
    )
    commit(ROOT / f"{NAME}.json", spec)
    print("Relative path", hashof(spec), flush=True)
    return rule


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("register", "train", "tune", "dev", "test"))
    part = p.parse_args().part
    rule = register()
    if part != "register":
        report(part, rule)
