"""A deterministic analysis of predicted swaps, separately from the sampled outcome."""

import argparse
import itertools
import math
from collections import Counter, defaultdict
from statistics import mean

from .align import rankings
from .analysis import write
from .assessment import TRIALS, identity
from .diagnostics import infer
from .freeze import hashof, load
from .grid import experiment
from .involution import ROOT
from .results import turn_score
from .transpose import ARM, CONDITIONS, SIZES, filename, finish, inputs, plan

POLICIES = ("plain", "transposed", "probability", "first", "last", "aligned", "lexical", "privileged")
H = ROOT / "reports"


def choose(data, doc, pair):
    a, b = data["words"]
    u, v = data["observed"], data["intervention"]
    assert doc.history.lower().index(a) >= 0 and doc.history.lower().index(b) >= 0
    assert "___" in doc.query and a != b
    mass = math.exp(u[a]) - math.exp(u[b]) - math.exp(v[a]) + math.exp(v[b])
    assert data["plain"] == (a if u[a] >= u[b] else b)
    margin = (u[a] - u[b] + (v[b] - v[a])) / 2
    assert data["margin"] == margin
    assert data["transposed"] == (a if margin >= 0.0 else b)
    return dict(
        plain=data["plain"],
        transposed=data["transposed"],
        probability=a if mass >= 0.0 else b,
        first=a,
        last=b,
        aligned=rankings(doc, (a, b))[0],
        lexical=rankings(doc)[0],
        privileged=rankings(doc, pair)[0],
    )


def score_episode(rows, docs, answers):
    assert len(rows) == 4 and len(answers) == len(docs) == 2
    choices = {r["target"] for r in rows}
    assert len(choices) == 2 and set(rows[0]["choices"]) == choices
    left, right = docs
    a, b = answers
    q = rows[0]
    same_set = all(set(d["words"]) == choices for d in answers)
    exact = same_set and left.swap(*a["words"]) == right and right.swap(*b["words"]) == left
    exact_score = exact and a["observed"] == b["intervention"] and a["intervention"] == b["observed"]
    result = dict(source=q["source"], episode=q["group"], rel=q["rel"], level=q["level"])
    result.update(
        captures=sum(r["target"] in d["words"] for r, d in zip(rows[::2], answers, strict=True)) / 2,
        both_values=sum(set(d["words"]) == choices for d in answers) / 2,
        both_histories=int(same_set),
        exact=int(exact),
        matched=int(exact_score),
        mirrored=sum(d["switches"] for d in answers) / 2,
    )
    systems = [choose(d, doc, choices) for d, doc in zip(answers, docs, strict=True)]
    assert all(set(x) == set(POLICIES) for x in systems)
    for key in POLICIES:
        words = [x[key] for x in systems]
        scores = [turn_score(words[i // 2], "stop", r, "recall")[0] for i, r in enumerate(rows)]
        right = [s["hit"] for s in scores]
        assert right[::2] == right[1::2]
        result.update(
            {
                key + "_joint": int(all(right)),
                key + "_hit": mean(right),
                key + "_change": int(words[0] != words[1]),
                key + "_valid": int(set(words) == choices),
                key + "_outside": mean(s["outside"] for s in scores),
                key + "_misreject": mean(s["misreject"] for s in scores if "misreject" in s),
            }
        )
    result["gain"] = result["transposed_joint"] - result["plain_joint"]
    result["marginal"] = result["transposed_hit"] - result["plain_hit"]
    if exact_score:
        assert result["transposed_valid"] == 1
        assert result["transposed_joint"] == result["transposed_hit"]
        assert result["gain"] >= 0
        if result["plain_hit"] != 0.5:
            assert result["plain_hit"] == result["transposed_hit"]
    return result


def read(b, part, name, c):
    x = load(filename(b, part, name, c))
    rows, docs = inputs(part, c)
    assert len(x["rows"]) == len(docs) == len(rows) // 2
    data = [
        score_episode(rows[i : i + 4], docs[i // 2 : i // 2 + 2], x["rows"][i // 2 : i // 2 + 2])
        for i in range(0, len(rows), 4)
    ]
    assert data
    cost = {}
    for field in ("actual", "alternate"):
        for key, val in x[field].items():
            cost[f"{field}_{key}"] = val
    cost["seconds"] = x["seconds"]
    cost["fresh_histories"] = len(docs)
    cost["turns"] = len(rows)
    return dict(data=data, cost=cost, tag=x["tag"])


def aggregate(observations):
    sequences = [r["data"] for r in observations]
    assert len(sequences) in (1, 3)
    raw = [x for v in sequences for x in v]
    assert all([r["episode"] for r in seq] == [r["episode"] for r in sequences[0]] for seq in sequences)
    avg = {k: mean(d[k] for d in raw) for k in raw[0] if k not in ("episode", "source", "level", "rel")}
    cost = {k: sum(r["cost"][k] for r in observations) for k in observations[0]["cost"]}
    strata = Counter()
    for r in raw:
        old, new = 2 * r["plain_hit"], 2 * r["transposed_hit"]
        key = ("closed" if r["matched"] else "other") + f"-{int(old)}-{int(new)}"
        strata[key] += 1
    out = dict(count=len(raw), episodes=len(sequences[0]), avg=avg, cost=cost, counts=dict(strata))
    diffs = {}
    for metric, vs in (
        ("gain", None),
        ("marginal", None),
        ("transposed_joint", "first_joint"),
        ("transposed_joint", "aligned_joint"),
        ("transposed_joint", "lexical_joint"),
    ):
        bycase = defaultdict(list)
        trial_means = []
        for series in sequences:
            delta = []
            for v in series:
                x = v[metric] - (v[vs] if vs else 0)
                bycase[v["source"]].append(x)
                delta.append(x)
            trial_means.append(mean(delta))
        desc = metric + "-" + vs if vs else metric
        diffs[desc] = infer([mean(x) for _, x in sorted(bycase.items())])
        diffs[desc]["trials"] = trial_means
    out["comparisons"] = diffs
    return out


def report(part, partial=False):
    if part == "test":
        assert not partial
        for b in SIZES:
            finish(b)
    stamp = {s: identity("binding/" + s + ".py") for s in ("involution", "transpose", "align", "transpose_report")}
    for b in SIZES:
        z = {}
        for arm, c in itertools.product(("frozen", *ARM), CONDITIONS):
            names = [f"frozen-{b}"] if arm == "frozen" else [experiment(b, arm, t).name for t in TRIALS]
            if partial:
                names = names[:1]
            if not all(filename(b, part, n, c).is_file() for n in names):
                assert partial
                continue
            values = [read(b, part, name, c) for name in names]
            sm = aggregate(values)
            z.setdefault(arm, {})[c] = sm
            d = sm["avg"]
            print(
                b,
                arm,
                c,
                sm["episodes"],
                *(
                    f"{d[k] * 100:.1f}"
                    for k in (
                        "plain_joint",
                        "transposed_joint",
                        "first_joint",
                        "aligned_joint",
                        "lexical_joint",
                        "both_histories",
                        "matched",
                    )
                ),
                "pp",
                *(f"{v * 100:.1f}" for v in sm["comparisons"]["gain"]["trials"]),
                flush=True,
            )
        output = "pilot" if partial else part
        write(H / output / f"projection-{b}.json", dict(data=z, design=hashof(plan()), analysis=stamp, part=part))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("dev", "test"))
    cli.add_argument("--partial", action="store_true")
    a = cli.parse_args()
    report(a.part, a.partial)
