"""Blind reviewer checks and concordance.

Scores on selected outputs describe a stratified subsample. A duplicate question
saves model work but is never treated as another independent reviewer decision.
"""

import argparse
import json
from collections import Counter, defaultdict
from statistics import mean

from .assessment import identity
from .blind import FOLDER, JUDGES, output
from .freeze import attest, commit, hashof, load

LABELS = "ABC"


def reviewed(part, stage):
    source = output(part, stage)
    data = load(source)
    assert data["code"] == identity("binding/blind.py")
    votes = {}
    for judge in JUDGES:
        base = FOLDER / part / judge / stage
        spec = load(base.with_suffix(".json"))
        raw = base.with_suffix(".jsonl")
        done = load(base.with_suffix(".done"))
        assert done["outputs"] == identity(str(raw)) and done["spec"] == hashof(spec)
        assert spec["inputs"] == identity(str(source)) and spec["model"] == identity(str(attest(judge)))
        assert spec["implementation"] == identity("binding/reviewer.py") and spec["reviewer"] == judge
        votes[judge] = {}
        with raw.open() as stream:
            for x in map(json.loads, stream):
                assert x["answer"] in LABELS and x["qid"] not in votes[judge]
                votes[judge][x["qid"]] = x["answer"]
        assert list(votes[judge]) == list(data["questions"])
    return [e | {k: v[e["qid"]] for k, v in votes.items()} for e in data["private"]]


def grouping(rows, keys):
    d = defaultdict(list)
    for x in rows:
        d[tuple(x[k] for k in keys)].append(x)
    return d


def concordance(a, b):
    """Order matters for recalls. Rows of the matrix are labels from a."""
    a, b = list(a), list(b)
    z = Counter(zip(a, b, strict=True))
    n = len(a)
    assert n and sum(z.values()) == n
    assert set(a) | set(b) <= set(LABELS)
    mat = [[z[x, y] for y in LABELS] for x in LABELS]
    ref = Counter(a)
    pred = Counter(b)
    observed = sum(z[i, i] for i in LABELS) / n
    expected = sum(ref[i] * pred[i] for i in LABELS) / (n * n)
    rec = {i: z[i, i] / ref[i] for i in LABELS if ref[i]}
    return dict(
        n=n,
        table=mat,
        agreement=observed,
        balanced=mean(rec.values()),
        recall=rec,
        kappa=(observed - expected) / (1.0 - expected) if expected < 1 else None,
    )


def compare(rows):
    def compare_on(xs):
        def score(label, r):
            return concordance((x[label] for x in xs), (x[r] for x in xs))

        d = {"agreement": score(*JUDGES)}
        if "answer" in xs[0]:
            d.update({k: score("answer", k) for k in JUDGES})
        return d

    unique = {x["qid"]: x for x in rows}
    if "answer" in rows[0]:
        assert all(unique[x["qid"]]["answer"] == x["answer"] for x in rows)
    return dict(all=compare_on(rows), distinct=compare_on(list(unique.values())))


def reading(rows):
    result = {}
    for (domain,), xs in grouping(rows, ["condition"]).items():
        groups = grouping(xs, ["group"])
        for a in groups.values():
            assert len(a) == 4
            assert {v["h"] * 2 + v["flip"] for v in a} == set(range(4))
            assert Counter(z["answer"] for z in a) == {"A": 2, "B": 2}
        readers = {}
        for reader in [*JUDGES, "both"]:

            def good(z, reader=reader):
                selected = JUDGES if reader == "both" else (reader,)
                return all(z[k] == z["answer"] for k in selected)

            scores = {k: int(all(map(good, v))) for k, v in groups.items()}
            readers[reader] = dict(
                across_worlds_and_orders=mean(scores.values()),
                cases=scores,
                one_order=mean(good(x) for x in xs if x["flip"] == 0),
                all_orders=mean(good(x) for x in xs),
            )
            if reader != "both":
                pairs = grouping(xs, ["group", "h"])
                readers[reader].update(
                    unclear=mean(x[reader] == "C" for x in xs),
                    order_consistent=mean(
                        (x[reader], y[reader]) in (("A", "B"), ("B", "A"), ("C", "C")) for x, y in pairs.values()
                    ),
                )
        result[domain] = dict(
            n=len(groups), subjects=len({x["source"] for x in xs}), scores=readers, ratings=compare(xs)
        )
    if {"prose", "random"} <= result.keys():
        selected = result["prose"]["scores"]["both"]["cases"]
        raw = result["random"]["scores"]["both"]["cases"]
        assert set(selected) <= set(raw)
        result["screening"] = dict(
            n=len(selected),
            same=0,
            unfiltered=mean(raw.values()),
            same_sources_gain=mean(selected[k] - raw[k] for k in selected),
            same_sources_unfiltered=mean(raw[k] for k in selected),
        )
        same = 0
        pairs = grouping(rows, ["condition", "group"])
        for k in selected:
            same += int({x["qid"] for x in pairs["random", k]} == {x["qid"] for x in pairs["prose", k]})
        result["screening"]["same"] = same
    return result


def summarize(xs):
    refs = defaultdict(list)
    for x in xs:
        refs[x["source"]].append(x)

    def average(form):
        return mean(mean(form(y) for y in recs) for recs in refs.values())

    def pass_both(y):
        return int(y["stopped"] and all(y[k] == "A" for k in JUDGES))

    return dict(
        n=len(xs),
        n_sources=len(refs),
        distinct=len({x["qid"] for x in xs}),
        by_reader={k: {label: average(lambda z, k=k, label=label: z[k] == label) for label in LABELS} for k in JUDGES},
        any_negative=average(lambda y: any(y[k] == "B" for k in JUDGES)),
        both=average(pass_both),
        unclear=average(lambda y: any(y[k] == "C" for k in JUDGES)),
        by_source={k: mean(map(pass_both, v)) for k, v in refs.items()},
        agreement=concordance([x[JUDGES[0]] for x in xs], [x[JUDGES[1]] for x in xs]),
    )


def responses(rows):
    result = {}
    for (rubric,), xs in grouping(rows, ["rubric"]).items():
        data = {}
        for (b, method), sample in grouping(xs, ["b", "method"]).items():
            scores = summarize(sample)
            scores["trial"] = {k: summarize(z)["both"] for (k,), z in grouping(sample, ["trial"]).items()}
            if rubric in ("speech", "verify"):
                scores["truth"] = {str(k): summarize(z)["both"] for (k,), z in grouping(sample, ["match"]).items()}
            data[f"{b}-{method}"] = scores
        result[rubric] = dict(methods=data, agreement=compare(xs))
        if rubric in ("unknown", "refuse"):
            result[rubric]["automatic"] = {str(k): summarize(v) for (k,), v in grouping(xs, ["leak"]).items()}
        if rubric == "fill":
            result[rubric]["projection"] = {
                f"{k}-{y}": summarize(v) for (k, y), v in grouping(xs, ["form", "recovered"]).items()
            }
    return result


def report(part, stage):
    rows = reviewed(part, stage)
    if stage == "controls":
        scores = {r: compare(v) for (r,), v in grouping(rows, ["rubric"]).items()}
        for r, d in scores.items():
            print(part, stage, r, *[round(d["all"][j]["balanced"], 3) for j in JUDGES], d["all"]["agreement"]["kappa"])
    if stage == "sources":
        scores = reading(rows)
        for k, d in scores.items():
            if "scores" in d:
                print(part, stage, k, d["n"], *[round(z["across_worlds_and_orders"], 3) for z in d["scores"].values()])
    if stage == "answers":
        scores = responses(rows)
        for r, d in scores.items():
            print(part, stage, r, d["agreement"]["all"]["agreement"]["kappa"])
    commit(FOLDER / part / (stage + "-report.json"), scores)


def tests():
    assert concordance("ABC", "ABC")["kappa"] == 1
    assert concordance("AAA", "AAA")["kappa"] is None
    assert concordance("ABCABC", "BCABCA")["kappa"] < 0
    assert concordance("ABCC", "AACC")["balanced"] == 2 / 3
    for part, stage in [("dev", "controls"), ("dev", "sources"), ("dev", "answers"), ("test", "sources")]:
        raw = load(output(part, stage))
        v = [x | {j: x.get("answer", "A") for j in JUDGES} for x in raw["private"]]
        if stage == "sources":
            z = reading(v)
            assert z["main"]["scores"]["both"]["all_orders"] == 1.0
        if stage == "controls":
            for group in grouping(v, ["rubric"]).values():
                check = compare(group)
                assert check["all"]["agreement"]["kappa"] == 1.0
        if stage == "answers":
            out = responses(v)
            assert set(out) == {"speech", "verify", "fill", "refuse", "unknown", "clarify"}
        print("Checked", part, stage, len(v), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["tests", "dev", "test"])
    cli.add_argument("stage", nargs="*")
    args = cli.parse_args()
    if args.part == "tests":
        tests()
    else:
        for stage in args.stage:
            report(args.part, stage)
