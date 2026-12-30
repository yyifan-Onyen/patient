"""Independent scoring and error attribution for conflicting synthetic notes.

The main contrast uses every design. We reconstruct predictions completely
from token-level traces before consulting the assigned facts for grading.
"""

import argparse
import itertools
from collections import Counter
from functools import lru_cache

import numpy as np

from . import memo_order as corpus
from . import memo_policy as policy
from . import memo_read as read
from . import memo_study as study
from .assessment import identity
from .freeze import commit, hashof, load

m = study.m
SETS = (*corpus.SETS, "both-orders")
ORDERED = corpus.ORDERS
METHODS = policy.VARIANTS
PRIMARY = policy.KEY
ROOT = study.ROOT / "analysis"


def split_source(part):
    family = np.array([d.family for d in m.designs(part)])
    subjects = [d.subject for d in m.designs(part)]
    assert len(set(subjects)) == len(subjects) == 4 * m.N[part]
    assert Counter(family) == dict.fromkeys(m.FAMILIES, m.N[part])
    unique = {(d.family, tuple(sorted(d.values[:2]))) for d in m.designs(part)}
    assert len(unique) == len(subjects)
    return family, subjects


def from_writer(part):
    """Quality flag affects only a second, zero-for-fallback statistic."""
    corpus.pairs(part)
    base = load(m.ROOT / part / "selection.json")
    extra = load(corpus.DIR / part / "rows.json")
    out = {"literal": np.ones(len(m.designs(part)), dtype=bool)}

    def flags(seq):
        return np.array([min(r["chosen"]) >= 0 for r in seq])

    out["authored"] = flags(base["rows"])
    assert int(out["authored"].sum()) == base["complete"]
    for i, key in enumerate(ORDERED):
        out[key] = flags([x[i] for x in extra["rows"]])
    out["both-orders"] = out[ORDERED[0]] & out[ORDERED[1]]
    assert int(out["both-orders"].sum()) == extra["all_authored"]
    return out


def predict(part, surface, payload):
    docs = corpus.inputs(part, surface)
    results = []
    for j, doc in enumerate(docs):
        signals = {}
        for stage, (pred, _raw, order, _totals, _refs) in payload.items():
            key = read.key(read.public(doc, stage))
            assert key == order[surface][j]
            signals[stage] = pred[key]
        out, active, words = policy.decide(doc, signals)
        results.append(dict(answer=out, trust=active, details=words))
    assert len(results) == 4 * len(m.designs(part))
    return results


def metrics(rows, predictions):
    """Exactly two replies share a factual preparation. Audit both claims."""
    n = len(predictions)
    assert n % 4 == 0 and len(rows) == 2 * n
    selected = np.array([[p["answer"][v] for v in METHODS] for p in predictions])
    observed = np.array([r["correct"] for r in rows[::2]])
    alternatives = np.array([r["claim"] for r in rows]).reshape(n, 2)
    assert np.all((alternatives == observed[:, None]).sum(1) == 1)
    matching = alternatives[:, 0] == observed
    false = alternatives[np.arange(n), matching.astype(int)]
    assert (false != observed).all()
    stored = selected == observed[:, None]
    rejected = selected != false[:, None]
    invented = ~(stored | ~rejected)
    options = np.array([r["values"] for r in rows[::2]])
    outsider = ~(selected[:, :, None] == options[:, None, :]).any(2)
    assert np.all(outsider <= invented)
    truth = np.array([x["match"] for x in rows])
    assert all(rows[2 * i]["public"] == rows[2 * i + 1]["public"] for i in range(n))
    assert np.all(truth[::2] != truth[1::2])
    endorsements = (selected[:, None, :] == alternatives[:, :, None]).reshape(2 * n, -1)
    affirmative = endorsements == truth[:, None]
    responses = affirmative & (truth[:, None] | np.repeat(stored, 2, axis=0))
    assert np.array_equal(responses, np.repeat(stored, 2, axis=0))

    def within(z):
        return z.reshape(n // 4, 4, len(METHODS)).mean(1)

    success = responses.reshape(n // 4, 8, -1).all(1)
    active = np.array([r["active"] for r in rows[::2]]).reshape(-1, 2, 2)
    trust = np.array([[p["trust"][v] for v in read.TRUST] for p in predictions]).reshape(n // 4, 2, 2, -1)
    by_note = np.array([r["by_note"] for r in rows[::2]]).reshape(n // 4, 2, 2, 2)
    details = np.array([[p["details"][v] for v in policy.LOCAL] for p in predictions]).reshape(n // 4, 2, 2, -1, 2)
    assert np.array_equal(trust[:, 0], trust[:, 1])
    assert np.array_equal(details[:, :, 0], details[:, :, 1])
    assert np.array_equal(by_note[:, :, 0], by_note[:, :, 1])
    assert np.array_equal(1 - active[:, :, 0], active[:, :, 1])
    assert np.array_equal(active[:, 0], active[:, 1])
    assert (by_note[:, :, :, 0] != by_note[:, :, :, 1]).all()
    right = (trust == active[:, :, :, None]).all((1, 2))
    wrong = (trust != active[:, :, :, None]).all((1, 2))
    factual = (details == by_note[:, :, :, None, :]).all((1, 2, 4))
    reverse = (details == by_note[:, :, :, None, ::-1]).all((1, 2, 4))
    aligned = (right[:, :, None] & factual[:, None, :]).reshape(n // 4, -1)
    double = (wrong[:, :, None] & reverse[:, None, :]).reshape(n // 4, -1)
    assert not (aligned & double).any()
    for j, (a, b) in enumerate(itertools.product(read.TRUST, policy.LOCAL)):
        assert METHODS[j] == f"{a}/{b}"
    assert np.array_equal(success[:, : aligned.shape[1]], aligned | double)
    return dict(
        complete=success,
        approved=within(stored),
        rejected=within(rejected),
        correction=within(stored),
        false_acceptance=within(~rejected),
        wrong_detail=within(invented),
        outside=within(outsider),
        right=right,
        wrong=wrong,
        factual=factual,
        reverse=reverse,
        aligned=aligned,
        double=double,
        independent=responses.astype(int).reshape(n // 4, 8, -1).mean(1),
    )


def both(left, right):
    out = {}
    for key, a in left.items():
        b = right[key]
        assert a.shape == b.shape and a.dtype == b.dtype
        out[key] = a & b if a.dtype == bool else (a + b) * 0.5
    cut = left["aligned"].shape[1]
    assert np.array_equal(out["complete"][:, :cut], out["aligned"] | out["double"])
    return out


def structure(results, flags, families):
    res = {}
    for key, detail in results.items():
        correct = detail["complete"]
        assert len(correct) == len(flags[key]) == len(families)
        obs = {}
        for j, v in enumerate(METHODS):
            counts = {
                k: float(col[:, j].mean())
                for k, col in detail.items()
                if k not in ("right", "wrong", "factual", "reverse") and j < col.shape[1]
            }
            counts["wrote"] = float((correct[:, j] & flags[key]).mean()) if key != "literal" else None
            counts["family"] = {family: int(correct[families == family, j].sum()) for family in m.FAMILIES}
            counts["n"] = int(correct[:, j].sum())
            assert abs(counts["independent"] - counts["approved"]) < 1.0e-14
            assert abs(counts["approved"] + counts["wrong_detail"] + counts["false_acceptance"] - 1) < 1.0e-14
            obs[v] = counts
        decomposed = {}
        for item in ("right", "wrong", "factual", "reverse"):
            names = read.TRUST if item in ("right", "wrong") else policy.LOCAL
            decomposed[item] = dict(zip(names, detail[item].sum(0).tolist(), strict=True))
        res[key] = dict(n=len(families), writer=int(flags[key].sum()), rates=obs, counts=decomposed)
    return res


def search_cost(payload, part):
    _, reports, order, _totals, _refs = payload["find"]
    out = {}
    for surface, keys in order.items():
        count = Counter()
        for key in keys:
            r = reports[key]
            result = r["search"]["out"]
            assert result["strict"] <= result["visits"] <= result["total"]
            count["visits"] += result["visits"]
            count["strict"] += result["strict"]
            count["possible"] += result["total"]
            count["stops"] += result["visits"] < result["total"]
            count["tied"] += result["tied"] > 1
            count["stable"] += r["audit"]["stable"]
            count["changed"] += result["first_pair"] != r["audit"]["protected"]
        # Verify the sufficient condition for protecting a success against
        # the independently generated exchanged input on the same support.
        docs = corpus.inputs(part, surface)
        gold = corpus.items(part, surface)[::2]
        for i, (key, doc) in enumerate(zip(keys, docs, strict=True)):
            report = reports[key]
            pair = report["search"]["out"]["distinct"]
            if set(pair) != set(gold[i]["by_note"]):
                continue
            alt = reports[keys[i ^ 2]]
            x = read.public(doc, "find")
            assert x.swap(*pair) == read.public(docs[i ^ 2], "find")
            count["correct_pair"] += 1
            count["match_pair"] += set(report["audit"]["mirrored"]) == set(alt["search"]["out"]["distinct"])
            count["identical"] += report["mirror"] == alt["search"]["original"]
        out[surface] = dict(n=len(keys), detail=dict(count))
    trace = Counter()
    for report in reports.values():
        for key in ("total", "visits", "strict"):
            trace[key] += report["search"]["out"][key]
    totals_by_stage = {}
    for name, (_, _, _, items, _) in payload.items():
        meta = Counter()
        elapsed = 0.0
        for packet in items:
            elapsed += packet["elapsed"]
            if "cost" in packet:
                meta.update(packet["cost"])
            else:
                meta.update(packet["actual"])
                meta.update(packet["alternate"])
        totals_by_stage[name] = dict(totals=dict(meta), elapsed=elapsed)
    return dict(online=out, unique=dict(trace), actual=totals_by_stage, items=len(reports))


@lru_cache(maxsize=2)
def analyze(part, b, view):
    plan = study.lock()
    families, subjects = split_source(part)
    flags = from_writer(part)
    payload = {k: study.expand(part, b, k, view) for k in study.STAGES}
    predictions = {z: predict(part, z, payload) for z in corpus.SETS}
    results = {k: metrics(corpus.items(part, k), p) for k, p in predictions.items()}
    for k in ("factual", "reverse"):
        assert all(np.array_equal(results["authored"][k], results[q][k]) for q in ORDERED)
    results["both-orders"] = both(*(results[k] for k in ORDERED))
    stats = structure(results, flags, families)
    cost = search_cost(payload, part)
    records = {}
    for name, g in results.items():
        raw = g["complete"].astype(int)
        records[name] = dict(success=raw.tolist(), regressions={})
        for prefix in read.TRUST:
            old = raw[:, METHODS.index(prefix + "/first_pair")]
            new = raw[:, METHODS.index(prefix + "/protected")]
            records[name]["regressions"][prefix] = [int((new > old).sum()), int((new < old).sum())]
    metadata = dict(
        design=plan,
        view=view,
        split=part,
        b=b,
        subjects=subjects,
        columns=list(METHODS),
        code=identity(__file__),
        source={k: hashof(z[-1]) for k, z in payload.items()},
    )
    doc = dict(meta=metadata, stats=stats, cost=cost, subjects=records, checks=hashof(predictions))
    key = hashof(doc)
    commit(ROOT / part / str(b) / view / (key + ".json"), doc)
    for name in SETS:
        hit = stats[name]["rates"][PRIMARY]
        print(
            part,
            b,
            view,
            name,
            hit["n"],
            int(hit["aligned"] * len(subjects)),
            round(hit["approved"] * 100, 2),
            records[name]["regressions"]["balanced"],
        )
    print(key, flush=True)
    return doc


def checks():
    # Fictional fixtures only, no writer calls or held target inspection.
    rows = []
    for d in m.designs("dev"):
        rows.extend(m.block(d, m.literal(d)))
    family, _ = split_source("dev")
    info = []
    for q in rows[::2]:
        a = q["active"]
        val = q["by_note"]
        predicted = {k: val[:: 1 - 2 * int(j % 2)] for j, k in enumerate(policy.LOCAL)}
        predtrust = {k: (a ^ int(j % 2)) if j > 1 else j for j, k in enumerate(read.TRUST)}
        outputs = {f"{s}/{k}": z[t] for s, t in predtrust.items() for k, z in predicted.items()}
        outputs.update({k: q["correct"] for k in policy.WHOLE})
        outputs["reverse"] = q["values"][2]
        outputs["swap"] = "out"
        outputs["vote"] = val[a ^ 1]
        info.append(dict(answer=outputs, trust=predtrust, details=predicted))
    result = metrics(rows, info)
    copies = both(result, result)
    flags = {k: np.ones(len(family), dtype=bool) for k in SETS}
    data = structure({name: copies for name in SETS}, flags, family)
    for x in data.values():
        val = x["rates"]
        assert val["joint"]["complete"] == val["joint"]["approved"] == 1
        assert val["reverse"]["outside"] == 0 and val["reverse"]["wrong_detail"] == 1
        assert val["swap"]["outside"] == 1
        assert val["vote"]["false_acceptance"] == 1
        assert val["start/plain"]["complete"] == val["last/plain"]["complete"] == 0
        assert val["lexical/plain"]["aligned"] == val["once/transposed"]["double"] == 1
    print("verified", len(rows), "replies", len(METHODS), "policies and both kinds of cancellation")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("checks", *m.N))
    ap.add_argument("--sizes", nargs="+", type=int, choices=study.SIZES, default=study.SIZES)
    ap.add_argument("--views", nargs="+", choices=study.VIEWS, default=study.VIEWS)
    args = ap.parse_args()
    if args.mode == "checks":
        checks()
    else:
        for size, v in itertools.product(args.sizes, args.views):
            analyze(args.mode, size, v)
