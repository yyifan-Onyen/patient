"""A complementary inference study, with a controlled use of the proposal.

A word retrieved by reciprocal syntactic similarity can stand in for a
reader's second guess. Each policy runs on an isolated conversation.
The cache stores only deterministic scores conditional on a public text and
a proposed exchange. Reuse never supplies a new word to an individual call.
"""

import argparse
import time
from dataclasses import asdict
from functools import lru_cache

from . import alternative as alt
from . import transpose as parent
from .assessment import TRIALS, identity
from .freeze import commit, hashof, load
from .involution import Reader, best_two, combine, visible

ROOT = parent.ROOT / "alternatives"
SIZES = parent.SIZES
CONDITIONS = parent.CONDITIONS
BATCH = parent.BATCH
POLICIES = ("default", "own", "statement")


def plans(h, base, word):
    # The two fields with masked evidence are built first. No view of the
    # current statement is allowed to change either of these fields.
    pair = tuple(base["words"])
    assert len(pair) == 2 and base["plain"] in pair
    own = alt.propose(h, base["plain"])
    chosen = {"default": pair, "own": own.pair if own.mutual else pair}
    asked = alt.propose(h, word)
    chosen["statement"] = asked.pair if asked.mutual else pair
    return chosen


def definition():
    return dict(
        parent=hashof(parent.plan()),
        programs={
            k: identity("binding/" + k + ".py")
            for k in ("alternative", "realign", "realign_report", "involution", "transfer", "transpose", "results")
        },
        sizes=list(SIZES),
        models={str(b): parent.methods(b) for b in SIZES},
        conditions=list(CONDITIONS),
        batch=BATCH,
        window=alt.WINDOW,
        policies=list(POLICIES),
    )


def register():
    path = ROOT / "plan.json"
    if not path.exists():
        assert not (ROOT / "test").exists() and not (parent.ROOT / "test").exists()
    d = definition()
    commit(path, d)
    print("Alternative retrieval", hashof(d))


@lru_cache(maxsize=10)
def records(part, c):
    rows, docs = parent.inputs(part, c)
    words = [alt.proposal(r["turn"], c) for r in rows]
    conversations = [visible(r, c) for r in rows]
    assert conversations[::2] == conversations[1::2] == docs
    return conversations, words


def path(part, b, m, c):
    return ROOT / part / str(b) / m / (c + ".json")


def book(part, b, m, c):
    checkpoint = parent.filename(b, part, m, c)
    data = load(checkpoint)
    assert data["tag"]["code"] == parent.code()
    assert data["tag"]["model"] == parent.model(b)
    assert data["tag"]["name"] == m and data["tag"]["condition"] == c
    assert data["tag"]["split"] == part and data["tag"]["size"] == b
    assert data["tag"]["weights"] == parent.eligible(b, part, [m])[m]
    texts, words = records(part, c)
    assert len(texts) == len(data["rows"]) * 2
    assert data["tag"]["inputs"] == hashof([asdict(d) for d in texts[::2]])
    return data, texts, words


def requests(data, texts, words):
    unique = {}
    entries = []
    for i, (h, x) in enumerate(zip(texts, words, strict=True)):
        row = data["rows"][i // 2]
        inquiry = plans(h, row, x)
        selectors = {}
        for branch, pair in inquiry.items():
            assert len(set(pair)) == 2 and pair == tuple(y for y in h.candidates() if y in pair)
            if pair == inquiry["default"]:
                selectors[branch] = -1
            else:
                selectors[branch] = unique.setdefault((h, pair), len(unique))
        entries.append(selectors)
    assert all(entries[j]["own"] == entries[j + 1]["own"] for j in range(0, len(entries), 2))
    return list(unique), entries


def additional(engine, tasks):
    """Fill only the missing prompt scores, holding the tensor shape policy fixed."""
    if not tasks:
        return [], dict(seconds=0.0, new=0)
    tic = time.monotonic()
    engine.cost.clear()
    views = []
    for text, pair in tasks:
        views.extend([(text, pair), (text.swap(*pair), pair)])
    # Identical histories and an identical pair request the same two scores.
    prompts = list(dict.fromkeys((h, tuple(sorted(p))) for h, p in views))
    shots = {}
    for off in range(0, len(prompts), 768):
        batch = prompts[off : off + 768]
        inputs, pairs = zip(*batch, strict=True)
        result = best_two(engine, inputs, parent.VIEW, pairs)
        for request, (p, d) in zip(batch, result, strict=True):
            assert request[1] == tuple(p)
            shots[request] = d
    outs = []
    for h, p in tasks:
        xy = tuple(sorted(p))
        outs.append(combine(list(p), shots[h, xy], shots[h.swap(*p), xy]))
    return outs, dict(engine.cost, seconds=time.monotonic() - tic, new=len(tasks), readings=len(prompts))


def meta(part, b, m, c, req, selectors):
    return dict(
        version=hashof(definition()),
        parent=identity(parent.filename(b, part, m, c)),
        name=m,
        part=part,
        size=b,
        condition=c,
        map=hashof(selectors),
        requests=hashof([(asdict(h), p) for h, p in req]),
    )


def verify(part, b, m, c):
    data, texts, words = book(part, b, m, c)
    req, selectors = requests(data, texts, words)
    result = load(path(part, b, m, c))
    assert result["meta"] == meta(part, b, m, c, req, selectors)
    assert len(req) == len(result["rows"])
    for (_, p), record in zip(req, result["rows"], strict=True):
        assert list(p) == record["words"]
        assert record == combine(list(p), record["observed"], record["intervention"])
    return data, result, selectors, texts, words


def run(part, b, names, conditions):
    assert load(ROOT / "plan.json") == definition()
    if part == "test":
        parent.finish(b)
    engine = None
    for m in names:
        for c in conditions:
            folder = path(part, b, m, c)
            if folder.exists():
                verify(part, b, m, c)
                continue
            data, texts, words = book(part, b, m, c)
            req, selectors = requests(data, texts, words)
            if engine is None:
                engine = Reader(b, batch=BATCH)
            if engine.label != m:
                engine.set_weights(m)
            rows, cost = additional(engine, req)
            commit(
                folder, dict(meta=meta(part, b, m, c, req, selectors), rows=rows, cost=cost, device=engine.placement)
            )
            print(part, b, m, c, len(texts), len(req), round(cost["seconds"], 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["register", "dev", "test"])
    p.add_argument("b", nargs="?", type=int, choices=SIZES)
    p.add_argument("--trials", nargs="+", type=int, choices=TRIALS, default=TRIALS)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    p.add_argument("--frozen-only", action="store_true")
    opt = p.parse_args()
    if opt.part == "register":
        register()
    else:
        names = [
            m
            for m in parent.methods(opt.b)
            if m.startswith("frozen") or (not opt.frozen_only and int(m.rsplit("-", 1)[1]) in opt.trials)
        ]
        run(opt.part, opt.b, names, opt.conditions)
