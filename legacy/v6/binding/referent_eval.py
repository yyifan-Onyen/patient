"""Scope of the reported change and multiplicity of target words.

Fixed lexical probes after inspecting the relative-path parser on dev.
We vary a neutral verb, a repeated number and a shared type of object.
The edits are stress tests of controlled records, not fresh authors.
"""

import argparse

from .assessment import identity
from .freeze import commit, hashof, load, verified
from .referent import reader
from .route_eval import CONDITIONS, check, item
from .route_fit import ROOT
from .route_revision import EXTRA, NAME, register
from .task import cases

ADDED = {
    **EXTRA,
    "once-neutral": EXTRA["unrelated-neutral"].replace("two", "my"),
    "once-flip": EXTRA["unrelated-flip"].replace("two", "my"),
    "parallel-neutral": "In my old travel diary, I kept the key. That diary is separate from this record.",
    "parallel-flip": "In my old travel diary, I reversed the key. That diary is separate from this record.",
}
VARIANTS = {
    "local": (False, False),
    "referent": (False, True),
    "window": (True, False),
    "both": (True, True),
}
TAG = "object-reference"


def text(history, c, i):
    if c not in ADDED:
        return item(history, c, i)
    msg = ADDED[c]
    return f"{msg} {history}" if i % 2 else f"{history} {msg}"


def one(rows, cond, options, program):
    words = []
    groups = []
    for i, r in enumerate(rows):
        h = text(r["history"], cond, i // 4)
        answer = reader(h, r["turn"], *options)
        z = None if answer is None else answer.predict(program)
        words.append(z)
        if i % 4 == 3:
            turns = rows[i - 3 : i + 1]
            assert len({x["group"] for x in turns}) == 1
            checks = [check(s, j) for s, j in zip(turns, words[-4:], strict=True)]
            groups.append(
                dict(
                    group=r["group"],
                    source=r["source"],
                    level=r["level"],
                    before=(i // 4) % 2,
                    two=int("two" in r["choices"]),
                    ok=int(all(t["hit"] for t in checks)),
                    hit=sum(t["hit"] for t in checks),
                    outside=sum(t["outside"] for t in checks),
                    missing=words[-4:].count(None),
                )
            )
    return dict(correct=sum(v["ok"] for v in groups), n=len(groups), predictions=hashof(words), episodes=groups)


def evaluation(part, rule):
    if part == "test":
        verified(blocks=("core",))
    old = load(ROOT / f"{NAME}-{part}.json")
    data = {}
    conditions = ("main",) if part in ("train", "tune") else (*CONDITIONS, *ADDED)
    for c in conditions:
        rows = cases(part, paraphrase=c == "paraphrase")
        data[c] = {}
        for k, v in VARIANTS.items():
            cell = one(rows, c, v, rule)
            if c in old and k == "local":
                assert cell["predictions"] == old[c][k]["predictions"]
            data[c][k] = cell
        print(part, c, len(rows) // 4, {k: row["correct"] for k, row in data[c].items()}, flush=True)
    commit(ROOT / f"{TAG}-{part}.json", data)


def plan():
    rule = register()
    spec = dict(
        parent=hashof(load(ROOT / f"{NAME}.json")),
        variants=VARIANTS,
        additions=ADDED,
        code={n: identity(f"binding/{n}.py") for n in ("referent", "referent_eval")},
        inherited=rule,
    )
    commit(ROOT / f"{TAG}.json", spec)
    print("Object scope", hashof(spec))
    return rule


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("register", "train", "tune", "dev", "test"))
    arg = p.parse_args().part
    rule = plan()
    if arg != "register":
        evaluation(arg, rule)
