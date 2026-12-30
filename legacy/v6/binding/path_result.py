"""Evaluate one fixed decoder plus paired alternatives, by source.

Compute all predictions before scoring. Fit, gate and inference take
only a public input, an answer to be checked, and a recorded prediction.
No test case is used to select the decoder. The source of the interventions
is passed only to this evaluator.
"""

import argparse
from collections import defaultdict
from statistics import mean

from . import path_reader as probe
from .assessment import identity
from .diagnostics import infer
from .freeze import commit, hashof, load, verified
from .path_scope import CONDITIONS, FORMS, LEARNERS, ROOT, SCENES, SIZES, public, source, validated
from .path_vote import encode, fit
from .rules import read_notes
from .transfer import observed
from .transpose import eligible, filename, inputs
from .witness import PARTITIONS, destination, fingerprint, label, select


def read_variants(decoder, text, q, x):
    paths = {k: encode(text, q, x, k) for k in ("global", "sentence", "clause")}
    ans = {k: decoder.answer(z) if z else None for k, z in paths.items()}
    y = paths["clause"]
    candidates = set() if y is None else decoder.candidates(y)
    ans.update(
        closest=None if y is None else y.words[y.surface],
        copy=None if y is None else y.words[y.surface ^ y.features[1]],
        lookup=decoder.lookup(y) if y else None,
        consensus=next(iter(candidates)) if len(candidates) == 1 else None,
        gated=ans["clause"] if y and decoder.supported(y) else None,
    )
    return ans


def parse(text, turn):
    try:
        return read_notes(text, turn)
    except (KeyError, ValueError, AssertionError, IndexError, StopIteration):
        return None


def summarise(rows, items, truth):
    assert len(rows) == len(items) == len(truth) and len(items) % 4 == 0
    scores = {}
    for method in items[0]:
        est = [z[method] for z in items]
        hit = [x == y for x, y in zip(est, truth, strict=True)]
        whole = defaultdict(list)
        groups = []
        for j in range(0, len(hit), 4):
            q = int(all(hit[j : j + 4]))
            groups.append(q)
            whole[rows[j]["source"]].append(q)
        scores[method] = dict(
            n=len(groups),
            complete=sum(groups),
            joint=mean(groups),
            individual=mean(hit),
            source={s: mean(v) for s, v in whole.items()},
            episodes=groups,
            abstention=est.count(None),
            digest=hashof(est),
        )
    return scores


def speaker(part, b, neural):
    if part == "test":
        assert verified(("core",))
    obj = validated()
    predictor = fit(b, 27)[0]
    rows = source(part)
    replies = {k: probe.verify(part, b, k) for k in LEARNERS} if neural else {}
    results = {}
    assert all(len(a) == len(rows) * len(SCENES) for a in replies.values())
    for j, scene in enumerate(SCENES):
        style, order, flip = scene
        public_inputs = public(part, *scene)
        decisions = []
        for i, (h, r) in enumerate(zip(public_inputs, rows, strict=True)):
            w = observed(r["turn"])[1]
            a = read_variants(predictor, h.history, h.query, w)
            a["parser"] = parse(h.history, r["turn"])
            for k, y in replies.items():
                response = y[j * len(rows) + i]
                a[f"{k}_first"] = response["plain"]
                a[f"{k}_contrast"] = response["transposed"]
            decisions.append(a)
        gold = [rows[i ^ (flip * 2)]["target"] for i in range(len(rows))]
        results[f"{style}-{order}-{flip}"] = summarise(rows, decisions, gold)
    table = {}
    for f in FORMS:
        score_sets = [v for k, v in results.items() if k.startswith(f + "-")]
        assert len(score_sets) == 4
        summary = {}
        for method in score_sets[0]:
            cases = [s[method] for s in score_sets]
            total = [int(all(vals)) for vals in zip(*(item["episodes"] for item in cases), strict=True)]
            assert len(total) == len(rows) // 4
            summary[method] = dict(
                n=len(total),
                solved=sum(total),
                all=mean(total),
                episode=mean(v["joint"] for v in cases),
                fraction=mean(v["individual"] for v in cases),
                failures=sum(v["abstention"] for v in cases),
                source=dict(zip((r["source"] for r in rows[::4]), total, strict=True)),
            )
        for m in ("global", "sentence", "clause"):
            summary[m]["delta"] = infer([v - summary["parser"]["source"][s] for s, v in summary[m]["source"].items()])
        table[f] = summary
        print(part, b, f, len(total), {k: v["solved"] for k, v in summary.items()}, flush=True)
    tag = f"scope-{b}" if neural else f"scope-program-{b}"
    commit(ROOT / part / (tag + ".json"), dict(plan=hashof(obj), cases=results, overall=table))


def frozen(part, b, c):
    key = "frozen"
    assert key in PARTITIONS
    name = label(b, key)
    path = filename(b, part, name, c)
    data = load(path)
    check = load(destination(part, b, key, c))
    assert data["tag"]["weights"] == eligible(b, part, [name])[name]
    assert check["meta"] == dict(
        checkpoint=name, study=hashof(fingerprint()), part=part, condition=c, parent=identity(str(path))
    )
    for d, queries in zip(data["rows"], check["edges"], strict=True):
        x = d["plain"]
        retained = select(d, queries) == x
        yield dict(frozen=x, exchange=d["transposed"], checked=select(d, queries)), retained


def natural(part, b):
    if part == "test":
        assert verified(("core", "transfer"))
    from .alternative import proposal

    obj = validated()
    decoder = fit(b, 27)[0]
    result = {}
    for c in CONDITIONS:
        rows, docs = inputs(part, c)
        original = list(frozen(part, b, c))
        assert len(original) == len(docs)
        records = []
        for i, r in enumerate(rows):
            h = docs[i // 2]
            x = proposal(r["turn"], c)
            ans = read_variants(decoder, h.history, h.query, x)
            ans["parser"] = parse(h.history, r["turn"])
            fixed, retained = original[i // 2]
            ans.update(fixed)
            ans["hybrid"] = ans["gated"] or ans["checked"]
            ans["parser_hybrid"] = ans["parser"] or ans["checked"]
            # A check only ever ran on a disagreement between readings.
            # Never change the answer in the absence of such a check.
            ans["guarded"] = ans["frozen"] if retained else ans["hybrid"]
            records.append(ans)
        scores = summarise(rows, records, [r["target"] for r in rows])
        assert all(u <= v for u, v in zip(scores["frozen"]["episodes"], scores["guarded"]["episodes"], strict=True))
        for method in ("hybrid", "parser_hybrid", "guarded", "checked"):
            for ref in ("frozen", "checked"):
                scores[method][ref] = infer([x - scores[ref]["source"][s] for s, x in scores[method]["source"].items()])
        result[c] = scores
        print(
            part,
            b,
            c,
            len(rows) // 4,
            "ungated",
            scores["gated"]["abstention"],
            {k: y["complete"] for k, y in scores.items()},
            flush=True,
        )
    commit(ROOT / part / f"transfers-{b}.json", dict(plan=hashof(obj), tables=result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "test"))
    ap.add_argument("tasks", nargs="+", choices=("program", "readers", "transfer"))
    ap.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    args = ap.parse_args()
    for task in args.tasks:
        for b in args.sizes:
            if task == "transfer":
                natural(args.split, b)
            else:
                speaker(args.split, b, task == "readers")
