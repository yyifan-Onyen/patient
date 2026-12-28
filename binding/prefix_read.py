"""Score newly worded endorsement and joint prompts only.

The detail reader cannot see the endorsement. Reuse its results byte for
byte, and also reuse any exact duplicate of a previously scored public item.
"""

import argparse
from dataclasses import asdict
from functools import lru_cache

from . import memo_metrics as score
from . import memo_policy as policy
from . import memo_prefix as px
from . import memo_read as read
from .assessment import identity
from .freeze import commit, hashof, load

study = px.study
ROOT = px.ROOT / "readers"
NEW = ("status", "full")
PRIMARY = study.MAIN


@lru_cache(None)
def plan(write=False):
    z = dict(
        parent=px.plan(),
        parameters=study.lock(),
        code=identity(__file__),
        stats=identity(score.__file__),
        phases=list(NEW),
        view=PRIMARY,
        tables=list(px.SURFACES),
        methods=list(policy.VARIANTS),
        endpoint="Both eight-reply episodes correct. First for positive and negative, then retain and retract.",
        validation="In addition report status under both renamings, detail recovery in each memo "
        "and correct decisions obtained by two reversals. No filtering by reviewer.",
        samples={k: hashof(px.records(k)) for k in px.m.N},
    )
    path = ROOT / "design.json"
    if write:
        assert all(not (ROOT / k).exists() for k in px.m.N)
        commit(path, z)
    assert z == load(path)
    return hashof(z)


@lru_cache(None)
def requests(part, stage):
    known = study.requests(part, stage)[0]
    novel, keys, material = {}, {}, {}
    for name in px.SURFACES:
        docs = px.inputs(part, name)
        material[name] = hashof([asdict(t) for t in docs])
        assigned = []
        for doc in docs:
            query = read.public(doc, stage)
            key = read.key(query)
            if key in known:
                assert known[key] == query
            else:
                assert novel.setdefault(key, query) == query
            assigned.append(key)
        keys[name] = assigned
    if stage not in NEW:
        assert not novel
    return novel, keys, hashof(dict(items=material, order=keys))


def partitions(part, b, stage):
    assert stage in NEW
    catalog, _, material = requests(part, stage)
    new = sorted(catalog)
    for j in range(0, len(new), study.CHUNK):
        take = new[j : j + study.CHUNK]
        path = ROOT / part / str(b) / stage / f"{j:06d}.json"
        tag = dict(keys=take, part=part, stage=stage, view=PRIMARY, size=b, plan=plan(), table=material)
        yield path, tag, [catalog[key] for key in take]


def run(b):
    reader = read.local.Reader(b, batch=study.BATCH)
    for part in px.m.N:
        for s in NEW:
            for path, tag, items in partitions(part, b, s):
                if not path.exists():
                    result, timing = read.apply(reader, s, items, PRIMARY)
                    doc = dict(tag=tag, values=result, cost=timing, placement=reader.placement)
                    study.verify(doc, tag, items)
                    commit(path, doc)
                doc = load(path)
                study.verify(doc, tag, items)
                print(b, part, s, len(items), round(doc["cost"]["elapsed"], 2), hashof(doc)[:12], flush=True)


def expand(part, b, stage):
    facts, _, _, _, refs = study.expand(part, b, stage, PRIMARY)
    novel, order, _ = requests(part, stage)
    lookup = {}
    if stage in NEW:
        for path, tag, items in partitions(part, b, stage):
            values = study.verify(load(path), tag, items)
            lookup.update(zip(tag["keys"], values, strict=True))
            refs.append(identity(str(path)))
    assert not (facts.keys() & lookup.keys())
    assert lookup.keys() == novel.keys()
    return facts | lookup, order, refs


def predict(surface, part, tables):
    answers = []
    for i, doc in enumerate(px.inputs(part, surface)):
        signals = {}
        for step, (facts, lookup, _) in tables.items():
            token = read.key(read.public(doc, step))
            assert token == lookup[surface][i]
            signals[step] = facts[token]
        reply, status, details = policy.decide(doc, signals)
        answers.append(dict(answer=reply, trust=status, details=details))
    return answers


def audit():
    print(plan(), flush=True)
    for part in px.m.N:
        for s in study.STAGES:
            novel, keys, stamp = requests(part, s)
            assert set(keys) == set(px.SURFACES)
            assert all(len(o) == 4 * len(px.m.designs(part)) for o in keys.values())
            if s in NEW:
                assert all(sum(len(z[-1]) for z in partitions(part, b, s)) == len(novel) for b in study.SIZES)
            print(part, s, len(novel), stamp, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("job", choices=("register", "audit", "run"))
    a.add_argument("--size", type=int, choices=study.SIZES)
    z = a.parse_args()
    print(plan(z.job == "register"), flush=True)
    if z.job == "audit":
        audit()
    if z.job == "run":
        assert z.size
        run(z.size)
