"""Audit blind, independent reading of individual memo components."""

import argparse
from collections import Counter

import numpy as np

from . import memo_metrics as metrics
from . import memo_review as rev
from .assessment import identity
from .freeze import commit, hashof

FIELDS = (*(f"fact-{w}-{i}-{k}" for w in range(2) for i in range(2) for k in range(3)), "trust-0", "trust-1")
INTENT = (0, 3, 6, 9, 12, 13)
SLICES = {
    "full": tuple(range(14)),
    "target": INTENT,
    "binding": INTENT[:4],
    "role": (1, 4, 7, 10),
    "irrelevant": (2, 5, 8, 11),
    "trust": INTENT[4:],
}


def result(part, name):
    scores = {}
    receipt = []
    cost = Counter()
    for dest, tag, texts in rev.chunks(name, part):
        rec = rev.validate(dest, tag, texts)
        receipt.append(identity(str(dest)))
        assert len(set(tag["inputs"])) == len(texts)
        for address, log in zip(tag["inputs"], rec["scores"], strict=True):
            assert address not in scores
            scores[address] = log
        cost.update(seconds=rec["seconds"], queries=len(texts), tokens=sum(rec["length"]))
    source, index = rev.inventory(part)
    readouts = {}
    keys = set()
    for key, entry in source.items():
        forms = rev.forms(entry)
        orders = [order for _, order in forms]
        addresses = [hashof(q) for q, _ in forms]
        keys.update(addresses)
        readouts[key] = rev.reading([scores[z] for z in addresses], orders)
    assert keys == set(scores)
    n = len(rev.m.designs(part))
    stream = {
        s: dict(
            index=np.full((n, len(FIELDS)), -1, dtype=int),
            intended=np.full((n, len(FIELDS)), -1, dtype=int),
            unknown=np.zeros((n, len(FIELDS)), bool),
            unanimous=np.zeros((n, len(FIELDS)), bool),
        )
        for s in rev.corpus.SETS
    }
    for row in index:
        key = row["address"]
        choice = readouts[key]
        d = stream[row["surface"]]
        i, j = row["i"], FIELDS.index(row["field"])
        assert d["index"][i, j] == -1
        assert 0 <= row["target"] < len(source[key][2]) - 1
        d["index"][i, j] = choice["index"]
        d["intended"][i, j] = row["target"]
        d["unknown"][i, j] = choice["index"] == len(source[key][2]) - 1
        d["unanimous"][i, j] = len(set(choice["individual"])) == 1
    for output in stream.values():
        assert (output["index"] >= 0).all()
        output["hit"] = output["index"] == output["intended"]
    return stream, dict(model=name, digest=hashof(receipt), cost=dict(cost), ids=len(source), index=hashof(index))


def stats(d):
    x = d["hit"]
    assert x.ndim == 2 and x.shape[1] == 14
    return dict(
        n=len(x),
        items=int(x.sum()),
        unclear=int(d["unknown"].sum()),
        unanimous=int(d["unanimous"].sum()),
        counts={k: int(x[:, idx].all(1).sum()) for k, idx in SLICES.items()},
    )


def aggregate(part):
    streams = {}
    records = {}
    for name in rev.REVIEWERS:
        streams[name], records[name] = result(part, name)
    report = {}
    agreement = {}
    for surface in rev.corpus.SETS:
        cols = {k: v[surface] for k, v in streams.items()}
        a, b = cols.values()
        assert np.array_equal(a["intended"], b["intended"])
        pair = a["index"] == b["index"]
        both = a["hit"] & b["hit"]
        agreement[surface] = both
        report[surface] = dict(
            by_model={k: stats(v) for k, v in cols.items()},
            agree=int(pair.sum()),
            items=int(both.sum()),
            eligible=int(both.all(1).sum()),
            concordant=int((pair & ~both).sum()),
            pairs=len(pair),
            joint={k: int(both[:, ix].all(1).sum()) for k, ix in SLICES.items()},
        )
        z = report[surface]
        print(
            part,
            surface,
            "individual",
            *[z["by_model"][k]["counts"]["full"] for k in cols],
            "agreement",
            z["agree"],
            "both",
            z["joint"],
            flush=True,
        )
    first, second = rev.corpus.ORDERS
    agreement["both-orders"] = agreement[first] & agreement[second]
    masks = {
        k: {key: values[:, ix].all(1).astype(int).tolist() for key, ix in SLICES.items()}
        for k, values in agreement.items()
    }
    info = dict(parent=rev.plan(), code=identity(__file__), split=part, models=records, surfaces=report, eligible=masks)
    commit(rev.FOLDER / "reports" / part / f"{hashof(info)}.json", info)
    print(hashof(info))
    return info


def sensitivity(part):
    masks = aggregate(part)
    material = {}
    for size in rev.study.SIZES:
        primary = metrics.analyze(part, size, rev.study.MAIN)
        rows = {}
        for surface, profiles in masks["eligible"].items():
            success = np.array(primary["subjects"][surface]["success"])
            out = {}
            for key in ("full", "target"):
                keep = np.array(profiles[key], dtype=bool)
                bank = {}
                approved = success[:, metrics.METHODS.index(metrics.PRIMARY)]
                for name in (metrics.PRIMARY, *metrics.policy.CONTRASTS):
                    passed = success[:, metrics.METHODS.index(name)]
                    advantage = approved - passed
                    bank[name] = dict(
                        success=int(passed[keep].sum()),
                        removed=int(passed[~keep].sum()),
                        sum_delta=int(advantage[keep].sum()),
                        lower=int(advantage[keep].sum()) - int((~keep).sum()),
                        upper=int(advantage[keep].sum()) + int((~keep).sum()),
                    )
                out[key] = dict(n=int(keep.sum()), size=len(keep), results=bank)
            rows[surface] = out
            print(size, surface, *(f"{x['results'][metrics.PRIMARY]['success']}/{x['n']}" for x in out.values()))
        material[str(size)] = dict(verification=hashof(primary), values=rows)
    pack = dict(source=hashof(masks), code=identity(__file__), models=material)
    commit(rev.FOLDER / "conditional" / part / f"{hashof(pack)}.json", pack)
    print(hashof(pack))
    return pack


def checks():
    a = np.ones((10, 14), dtype=bool)
    a[0, 1] = False
    a[1, 3] = False
    a[2, 13] = False
    z = stats(dict(hit=a, unknown=~a, unanimous=a))
    assert (
        z["items"] == 137
        and z["unclear"] == 3
        and z["counts"] == {"full": 7, "target": 8, "binding": 9, "role": 9, "irrelevant": 10, "trust": 9}
    )
    assert len(set(FIELDS)) == 14
    print("6 scopes passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("audit", "conditional", "check"))
    cli.add_argument("--parts", nargs="+", choices=rev.m.N, default=list(rev.m.N))
    args = cli.parse_args()
    if args.action == "check":
        checks()
    else:
        for split in args.parts:
            (aggregate if args.action == "audit" else sensitivity)(split)
