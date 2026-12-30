"""Neural controls for the new attribution test.

Build every request from one visible history and one marked question.
Sharing a deterministic scoring call between exactly identical requests
cannot introduce a word into the reader's vocabulary. The counterfactual
batch is recomputed separately. There is no lookup of another case.
"""

import argparse
import time
from dataclasses import asdict
from functools import lru_cache

from .freeze import commit, hashof, load
from .involution import Reader, best_two, combine
from .path_kernel import alternative
from .path_scope import BATCH, LEARNERS, ROOT, SCENES, SIZES, VIEW, public, source, validated
from .path_vote import mine
from .transfer import observed
from .transpose import eligible


def identify(doc, word):
    choices, _ = alternative(mine(doc.history), doc.query, word)
    if not (len(choices) == 2 and set(choices) <= set(doc.candidates())):
        return tuple(doc.candidates()[:2])
    return choices


@lru_cache(None)
def requests(part):
    slots = {}
    loc = []
    for scene in SCENES:
        for doc, r in zip(public(part, *scene), source(part), strict=True):
            _, word = observed(r["turn"])
            pair = identify(doc, word)
            assert len(set(pair)) == 2
            loc.append(slots.setdefault((doc, pair), len(slots)))
    docs, pairs = map(list, zip(*slots, strict=True))
    digest = hashof(dict(inputs=[asdict(d) for d in docs], pairs=pairs, selectors=loc))
    return docs, pairs, loc, digest


def path(part, name):
    return ROOT / part / (name + ".json")


def header(part, b, key):
    plan = validated()
    name = plan["models"][str(b)][key]
    docs, _, loc, checksum = requests(part)
    return dict(
        study=hashof(plan),
        split=part,
        size=b,
        method=key,
        model=name,
        weights=eligible(b, part, [name])[name],
        inputs=len(loc),
        unique=len(docs),
        digest=checksum,
    )


def verify(part, b, key):
    meta = header(part, b, key)
    item = load(path(part, meta["model"]))
    assert item["meta"] == meta
    _, pairs, loc, _ = requests(part)
    for y, pair in zip(item["rows"], pairs, strict=True):
        assert y == combine(list(pair), y["observed"], y["intervention"])
    return [item["rows"][i] for i in loc]


def run(parts, b, keys):
    engine = None
    for key in keys:
        for part in parts:
            meta = header(part, b, key)
            tag = meta["model"]
            dest = path(part, tag)
            if not dest.exists():
                if engine is None:
                    engine = Reader(b, batch=BATCH)
                if engine.label != tag:
                    engine.set_weights(tag)
                docs, pairs, _, _ = requests(part)
                start = time.monotonic()
                engine.cost.clear()
                z = best_two(engine, docs, VIEW, pairs)
                flip = [d.swap(*p) for d, p in zip(docs, pairs, strict=True)]
                w = best_two(engine, flip, VIEW, pairs)
                seconds = time.monotonic() - start
                cost = dict(engine.cost)
                results = []
                for (p, orig), (q, changed) in zip(z, w, strict=True):
                    assert p == q
                    results.append(combine(p, orig, changed))
                commit(dest, dict(meta=meta, rows=results, device=engine.placement, seconds=seconds, cost=cost))
                print("Scored", part, tag, len(docs), cost["tokens"], round(seconds, 2), flush=True)
            verify(part, b, key)
            print("Checked", part, tag, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("size", type=int, choices=SIZES)
    ap.add_argument("parts", nargs="+", choices=("dev", "test"))
    ap.add_argument("--methods", nargs="+", choices=LEARNERS, default=LEARNERS)
    cfg = ap.parse_args()
    run(cfg.parts, cfg.size, cfg.methods)
