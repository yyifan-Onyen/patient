"""Matched tests of an assumption. Keep noisy and oracle counts separate."""

import argparse
from collections import defaultdict
from statistics import mean

from . import mic
from .freeze import commit, hashof, load
from .involution import combine
from .protect_turn import counts
from .realign import requests
from .transpose import eligible


def choices(h, x, old, edit):
    raw = counts(h.history)
    note = counts(mic.clean(h.history))
    return {
        "plain": old,
        "free": edit,
        "count": old if raw[old] == raw[x] else edit,
        "once": old if raw[old] == 1 else edit,
        "note": old if note[old] == note[x] else edit,
        "absent": old if not raw[x] or raw[old] else edit,
    }


def get(part, b, name, c, fingerprint):
    rows, texts, words = mic.make(part, c)
    parent = mic.dest(part, name, c)
    record = load(parent)
    assert record["tag"] == dict(
        part=part,
        b=b,
        name=name,
        condition=c,
        payload=mic.fingerprint(part, c),
        design=fingerprint,
        model=eligible(b, part, [name])[name],
    )
    req, selectors = requests(record["main"], texts, words)
    assert selectors == record["indices"]
    assert len(req) == len(record["extra"])
    for item in record["main"]["rows"] + record["extra"]:
        assert item == combine(item["words"], item["observed"], item["intervention"])
    hits = defaultdict(list)
    for i, (h, x, index) in enumerate(zip(texts, words, selectors, strict=True)):
        base = record["main"]["rows"][i // 2]
        j = index["statement"]
        proposal = (record["extra"][j] if j != -1 else base)["transposed"]
        predictions = choices(h, x, base["plain"], proposal)
        truth = rows[i]["target"]
        # After ordinary evaluation, plug the truth into the same edits
        # to isolate possible losses even for a perfect first reading.
        check = choices(h, x, truth, proposal)
        for k in predictions:
            hits[k].append(int(predictions[k] == truth))
            hits[f"ideal_{k}"].append(int(check[k] == truth))
        protected = {"note", "absent"}
        if c != "one":
            protected.add("count")
        if c == "neither":
            protected.add("once")
        for k in protected:
            assert hits[k][-1] >= hits["plain"][-1] and hits[f"ideal_{k}"][-1]
    g = {k: [int(all(v[j : j + 4])) for j in range(0, len(rows), 4)] for k, v in hits.items()}
    log = dict(
        tag=record["tag"],
        turns=hashof(hits),
        key=[r["group"] for r in rows[::4]],
        groups=g,
        outcomes={
            k: dict(
                joint=mean(v),
                correct=sum(v),
                hit=mean(hits[k]),
                lost=sum(p > a for p, a in zip(g["plain"], v, strict=True)),
                gained=sum(p < a for p, a in zip(g["plain"], v, strict=True)),
                turns_lost=sum(p > a for p, a in zip(hits["plain"], hits[k], strict=True)),
                ideal_losses=len(v) - sum(g[f"ideal_{k}"]),
                ideal_turn_losses=len(hits[k]) - sum(hits[f"ideal_{k}"]),
            )
            for k, v in g.items()
            if not k.startswith("ideal_")
        },
    )
    print(
        part,
        name,
        c,
        "correct, lost, harms to perfect reader",
        {k: (v["correct"], v["lost"], v["ideal_losses"]) for k, v in log["outcomes"].items()},
        flush=True,
    )
    return log


def report(part, b):
    mark = mic.design()
    doc = {}
    for name in mic.arm(b):
        doc[name] = {c: get(part, b, name, c, mark) for c in mic.CONDITIONS}
        assert all(len(v["key"]) == len(set(v["key"])) for v in doc[name].values())
        assert len({hashof(v["key"]) for v in doc[name].values()}) == 1
    commit(mic.ROOT / part / f"results-{b}.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=mic.PARTS)
    p.add_argument("b", type=int, choices=mic.SIZES)
    args = p.parse_args()
    report(args.part, args.b)
