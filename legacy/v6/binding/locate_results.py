"""Test positional stability and correctness with matched response counts.

The prediction routines receive only a public history, the blanked question and
the relevant logits. The recorded target is opened in the episode evaluator.
"""

import argparse
from collections import defaultdict
from statistics import mean

import numpy as np

from . import erased, locate
from .assessment import identity
from .diagnostics import infer
from .freeze import commit, hashof, load, verified
from .transpose import inputs
from .witness_report import score


def validate(record, meta, items):
    assert record["meta"] == meta
    assert len(record["tokens"]) == len(record["rows"]) == len(items)
    assert all(0 < n <= locate.WINDOW for n in record["tokens"])
    assert sum(record["tokens"]) <= record["padded"]
    assert all(len(q[1]) == len(x) and np.isfinite(x).all() for x, q in zip(record["rows"], items, strict=True))
    return dict(
        requests=len(items), elapsed=sum(record["seconds"]), billed=record["padded"], tokens=sum(record["tokens"])
    )


def words(b, part, c, docs):
    scores = {}
    cost = {}
    parents = {}
    for tag in locate.READINGS:
        src, items = locate.queries(part, c, tag)
        source = locate.file(b, part, c, tag)
        raw = load(source)
        cost[tag] = validate(raw, locate.fingerprint(b, part, c, tag, src, items), items)
        parents[tag] = identity(str(source))
        scores[tag] = raw["rows"]
    assert all(len(v) == len(docs) for v in scores.values())
    out = [locate.decision({k: v[i] for k, v in scores.items()}, locate.pool(h)) for i, h in enumerate(docs)]
    return {k: [r[k] for r in out] for k in out[0]}, parents, cost


def positions(b, part, c, docs):
    scores = {}
    cost = {}
    parents = {}
    for view in erased.VIEWS:
        items, ids = erased.unique(part, c, view)
        path = erased.file(b, part, c, view)
        raw = load(path)
        cost[view] = validate(raw, erased.stamp(b, part, c, view, items, ids), items)
        cost[view]["tokens_full"] = sum(raw["tokens"][j] for j in ids)
        parents[view] = identity(str(path))
        scores[view] = [raw["rows"][j] for j in ids]
        assert len(scores[view]) == len(docs)
    out = defaultdict(list)
    for j, h in enumerate(docs):
        pool = locate.pool(h)
        z = {"erased-" + k: v[j] for k, v in scores.items()}
        z["erased"] = [a + b0 for a, b0 in zip(*z.values(), strict=True)]
        for k, v in z.items():
            assert len(pool) == len(v)
            out[k].append(pool[max(range(len(v)), key=v.__getitem__)])
    return dict(out), parents, cost


def measure(rows, docs, guesses):
    assert len(rows) == len(docs) * 2 and len(rows) % 4 == 0
    table = []
    for j in range(0, len(docs), 2):
        pair = docs[j : j + 2]
        group = rows[2 * j : 2 * j + 4]
        truth = [r["target"] for r in group[::2]]
        pools = [locate.pool(d) for d in pair]
        assert set(pools[0]) == set(pools[1]) and set(truth) <= set(pools[0])
        assert pair[0].swap(*truth) == pair[1]
        assert pools[0].index(truth[0]) == pools[1].index(truth[1])
        assert all(erased.request(pair[0], v) == erased.request(pair[1], v) for v in erased.VIEWS)
        dest = {}
        for method, labels in guesses.items():
            a = labels[j : j + 2]
            seen = score(a, group)
            hits = [x == t for x, t in zip(a, truth, strict=True)]
            idx = [u.index(z) for u, z in zip(pools, a, strict=True)]
            fixed = idx[0] == idx[1]
            assert seen["joint"] == int(all(hits)) and seen["hit"] == mean(hits)
            assert not seen["joint"] or fixed
            if method.startswith("erased"):
                assert fixed and hits[0] == hits[1]
            seen.update(
                same=int(fixed),
                coherent_error=int(fixed and not any(hits)),
                one=int(sum(hits) == 1),
                switched=int(a[0] != a[1]),
                same_wrong_word=int(a[0] == a[1] and not any(hits)),
            )
            assert seen["hit"] == seen["joint"] + seen["one"] / 2
            assert seen["same"] == seen["joint"] + seen["coherent_error"]
            dest[method] = seen
        table.append(
            dict(
                episode=group[0]["group"],
                source=group[0]["source"],
                m=len(pools[0]),
                truth=pools[0].index(truth[0]),
                methods=dest,
            )
        )
    return table


def paired(table, left, right, field="joint"):
    d = defaultdict(list)
    for row in table:
        y = row["methods"]
        d[row["source"]].append(y[left][field] - y[right][field])
    result = infer([mean(vals) for _, vals in sorted(d.items())])
    gain = [x[field] - y[field] for x, y in ((v["methods"][left], v["methods"][right]) for v in table)]
    return result | dict(episode=mean(gain), improve=sum(v > 0 for v in gain), regress=sum(v < 0 for v in gain))


def destination(b, part, c):
    return locate.ROOT / "analysis" / part / str(b) / (c + ".json")


def run(b, part, c):
    if part == "test":
        verified(blocks=("core",))
    rows, docs = inputs(part, c)
    values, p, t = words(b, part, c, docs)
    blind, q, z = positions(b, part, c, docs)
    table = measure(rows, docs, values | blind)
    metrics = next(iter(table[0]["methods"].values()))
    results = {k: {m: mean(row["methods"][k][m] for row in table) for m in metrics} for k in table[0]["methods"]}
    contrasts = {k: paired(table, "both", k) for k in ["inline", "list", "inline+", "list+", "erased"]}
    meta = dict(
        size=b,
        part=part,
        condition=c,
        visible=locate.locked(),
        masked=erased.locked(),
        evaluator=identity(__file__),
        columns=p | q,
        predictions=hashof(values | blind),
    )
    commit(
        destination(b, part, c),
        dict(
            meta=meta,
            cost=t | z,
            cases=table,
            scores=results,
            unit="episode",
            interval_unit="source",
            contrasts=contrasts,
        ),
    )
    for k in ("inline+", "inline-", "inline", "list+", "list-", "list", "both", "erased"):
        print(b, part, c, k, *(round(100 * results[k][m], 2) for m in ("hit", "same", "joint")), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "test"))
    cli.add_argument("--sizes", nargs="+", type=int, choices=locate.SIZES, default=locate.SIZES)
    cli.add_argument("--conditions", nargs="+", choices=locate.WRAPS, default=locate.WRAPS)
    args = cli.parse_args()
    for size in args.sizes:
        for condition in args.conditions:
            run(size, args.split, condition)
