"""Closed input and inference manifest for the two-recording challenge.

Each stage consumes only the reduced input type appropriate to it.
Identical reduced requests can share a deterministic call, including
when a statement is used in both directions of a word exchange.
"""

import argparse
import itertools
import time
from functools import lru_cache

from . import memo_order as corpus
from . import memo_policy as policy
from . import memo_read as inference
from .assessment import identity
from .freeze import attest, commit, hashof, load

m = corpus.m
ROOT = m.ROOT / "readers"
SIZES = (4, 8)
CHUNK = 384
BATCH = 48
SEED = 731657
PASSES = 20000
STAGES = inference.STAGES
MAIN = "word"
VIEWS = (MAIN, "copy")
FROZEN = ("memo_policy", "memo_search", "memo_trust", "memo_read", "memo_study", "response_study", "assessment")


@lru_cache(None)
def lock(write=False):
    doc = dict(
        parent=corpus.protocol(),
        axes=dict(sizes=list(SIZES), stages=list(STAGES), views=list(VIEWS), sets=list(corpus.SETS)),
        tools={k: identity("binding/" + k + ".py") for k in FROZEN},
        base={str(b): identity(str(attest(b))) for b in SIZES},
        batch=BATCH,
        chunk=CHUNK,
        variants=list(policy.VARIANTS),
        primary=dict(
            view=MAIN,
            method=policy.KEY,
            comparisons=list(policy.CONTRASTS),
            outcomes=list(policy.MEASURES),
            max_t=True,
            source="all designs, equal weight over four families and over designs within family",
            metric="all replies correct on all eight authored cells and separately on all sixteen order cells",
            alternative="copy the context to the left of the cloze, all standard policies descriptive",
            unit="design with a unique unordered value pair in its family",
            correction="Holm over 40 two-sided exact paired binary tests, all 40 bootstrap bands simultaneous",
            resampling="resample designs within each family, keep sizes, methods and surfaces paired",
            draws=PASSES,
            seed=SEED,
        ),
        diagnostics=[
            "original literal and each statement order separately, plus score zero for fallback use",
            "exclude no items for reviewer disagreement, give descriptive invariance and agreement",
            "correct trust and all four note facts, plus reversed trust and all four facts exchanged",
            "strictly separate descriptive sample accuracy, confirmation, correction and wrong facts",
            "guard may overwrite the first-pair decision only if the unordered pair is unstable",
            "actual queries, all hypothetical exchanges, and number with bound strictly above final value",
        ],
    )
    dest = ROOT / "plan.json"
    if write and not dest.exists():
        assert not any(m.ROOT.glob("*/drafts*"))
        assert not any(ROOT.glob("*/**/*.json"))
        commit(dest, doc)
    assert load(dest) == doc and len(set(policy.VARIANTS)) == 85
    return hashof(doc)


@lru_cache(None)
def requests(part, stage):
    catalog = {}
    order = {}
    header = {}

    def accept(row):
        value = inference.public(row, stage)
        token = inference.key(value)
        assert catalog.setdefault(token, value) == value
        return token

    for surface in corpus.SETS:
        pubs = corpus.inputs(part, surface)
        order[surface] = [accept(row) for row in pubs]
        header[surface] = corpus.digest(part, surface)
    keys = sorted(catalog)
    token = hashof(dict(sources=header, order=order, keys=keys))
    return catalog, keys, order, token


def chunks(part, b, stage, view):
    assert b in SIZES and view in VIEWS and stage in STAGES
    assert stage != "status" or view == MAIN
    data, keys, _, material = requests(part, stage)
    label = dict(plan=lock(), source=material, part=part, stage=stage, view=view, size=b)
    for j in range(0, len(keys), CHUNK):
        window = keys[j : j + CHUNK]
        path = ROOT / part / str(b) / stage / view / f"{j:05d}.json"
        yield path, dict(**label, keys=window), [data[k] for k in window]


def verify(record, tag, items):
    assert tag == record["tag"]
    assert len(items) == len(record["values"]) == len(tag["keys"]) > 0
    assert record["placement"]["gpu"] in ("4", "5", "6", "7")
    return [inference.validate(tag["stage"], x, y) for x, y in zip(items, record["values"], strict=True)]


def collect(engine, part, stage, view):
    last = time.monotonic()
    for i, (path, tag, items) in enumerate(chunks(part, engine.b, stage, view)):
        if not path.exists():
            values, cost = inference.apply(engine, stage, items, view)
            doc = dict(tag=tag, values=values, cost=cost, placement=engine.placement)
            verify(doc, tag, items)
            commit(path, doc)
        rec = load(path)
        verify(rec, tag, items)
        print(
            part, engine.b, stage, view, i, len(items), round(time.monotonic() - last, 2), hashof(rec)[:18], flush=True
        )
        last = time.monotonic()


def expand(part, b, stage, view):
    """Verify discrete decisions again before starting any scoring."""
    facts = {}
    raw = {}
    totals = []
    refs = []
    view = MAIN if stage == "status" else view
    for path, tag, items in chunks(part, b, stage, view):
        doc = load(path)
        result = verify(doc, tag, items)
        facts.update(zip(tag["keys"], result, strict=True))
        raw.update(zip(tag["keys"], doc["values"], strict=True))
        totals.append(doc["cost"])
        refs.append(identity(str(path)))
    data, keys, order, _ = requests(part, stage)
    assert sorted(facts) == keys == sorted(data)
    return facts, raw, order, totals, refs


def audit(part):
    print(part, lock())
    for k in STAGES:
        _, tokens, order, digest = requests(part, k)
        print(part, k, len(tokens), {s: len(set(o)) for s, o in order.items()}, digest, flush=True)
    for s in corpus.SETS:
        for x in corpus.inputs(part, s):
            names = inference.public(x, "status")
            assert names.renamed().renamed() == names
            inference.trust.lexical(names)
            notes = inference.public(x, "find")
            for pair in itertools.combinations(notes.pool(), 2):
                assert notes.swap(*pair).swap(*pair) == notes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("register", "check", "audit", "run"))
    p.add_argument("--size", type=int, choices=SIZES)
    p.add_argument("--parts", nargs="+", choices=m.N, default=list(m.N))
    p.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    a = p.parse_args()
    print("memo comparison", lock(a.cmd == "register"), flush=True)
    if a.cmd == "audit":
        for part in a.parts:
            audit(part)
    if a.cmd == "run":
        assert a.size in SIZES
        engine = inference.local.Reader(a.size, batch=BATCH)
        for part, v, s in itertools.product(a.parts, a.views, a.stages):
            if s == "status" and v != MAIN:
                continue
            collect(engine, part, s, v)
