"""Single-account combination of frozen and adapted readers. Exploratory analysis.

The first trial on development and some 4B controls informed the design.
All methods here identify alternatives from a single masked input. Trials
are kept apart. The 128-step vanilla control does not receive the program,
since this could put it over budget by the cost of the survey.
"""
import argparse
import itertools
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from statistics import mean

import numpy as np

from . import blank_replay, blank_study, coherence, pair_mass, transpose
from .assessment import TRIALS, identity, weights
from .blank_path import predict
from .diagnostics import infer
from .freeze import SIZES, commit, hashof, load
from .grid import experiment
from .sample import OUT

ROOT = OUT / "paired-prefixes"
CONDITIONS = transpose.CONDITIONS
TRAINING = ("paired", "shuffle", "vanilla")
TARGET = "route/mix"
MATCH = ("route/frozen", "route/trained", "route/direct", "route/normalized", "route/gate",
         "route/combined", "route/mix-shuffled", "mix", "trained", "frozen")
METHODS = ("frozen", "trained", "frozen1", "trained1", "mix", "direct", "normalized", "gate", "combined")
ORDERS = ("base", "trained", "confidence")


def study():
    return dict(
        lead=TARGET, compare=list(MATCH), readers=list(METHODS), orders=list(ORDERS),
        sizes=list(SIZES), trials=list(TRIALS), inputs=list(CONDITIONS),
        dev=[27], training=list(TRAINING), swap=hashof(transpose.plan()), select=blank_study.locked(),
        timing="exploratory, after training, first trial dev and several 4B diagnostic results",
        budget="rule shares each sampler's own original 8192 survey responses, not given to vanilla",
        unit="average episodes within condition, bootstrap profiles preserving multiplicity",
        files={k: identity("binding/"+k+".py") for k in (
            "pair_mass", "pair_mass_study", "blank_study", "blank_replay", "coherence", "transpose", "involution",
            "blank_path", "assessment", "diagnostics", "freeze", "grid",
        )},
    )


def check():
    doc = load(ROOT / "study.json")
    assert doc == study()
    return hashof(doc)


@lru_cache(None)
def rule(b, t):
    return blank_replay.fitted(b, t)


def answers(doc, z, y):
    """Both records come from the same input. Neither contains a candidate from the clinician."""
    names = doc.candidates()
    assert (set(z["words"]) | set(y["words"])) <= set(names)
    stats, used = pair_mass.read(names, (z, y))
    baseline = coherence.compare(y, z)
    preds = dict(frozen1=z["plain"], trained1=y["plain"], frozen=z["transposed"], trained=y["transposed"],
                 mix=stats["mixture"], direct=stats["direct"], normalized=stats["normalized"],
                 gate=baseline["checked"], combined=baseline["two_mirror"])
    assert set(preds) == set(METHODS) and set(preds.values()) <= set(names)
    return preds, used


def read(b, part, name, c, docs):
    path = transpose.filename(b, part, name, c)
    d = load(path)
    tag = d["tag"]
    assert tag["inputs"] == hashof([asdict(r) for r in docs])
    assert tag["code"] == transpose.code() and tag["weights"] == weights(name)
    assert tag["view"] == "word" and tag["batch"] == transpose.BATCH
    assert (tag["split"], tag["name"], tag["size"], tag["condition"]) == (part, name, b, c)
    usage = {k: {v: d[k][v] for v in ("inputs", "tokens", "padded", "batches", "seconds")}
             for k in ("actual", "alternate")}
    return d["rows"], dict(record=identity(str(path)), usage=usage)


def collect(b, part, c, arm, t, docs):
    name = experiment(b, "recall/"+arm, t).name
    frozen, original = read(b, part, f"frozen-{b}", c, docs)
    trained, adapted = read(b, part, name, c, docs)
    engine = None if arm == "vanilla" else rule(b, t)
    tally = Counter()
    preds = defaultdict(list)
    for x, z, y in zip(docs, frozen, trained, strict=True):
        choice, used = answers(x, z, y)
        active = None if engine is None else predict(engine, x.history, x.query)
        tally.update(inputs=1, routed=int(active is not None))
        for key, indices in used.items():
            tally[key] += len(indices)
            tally["last-"+key] += int(len(indices) == 1)
            if active is None:
                tally["open-"+key] += len(indices)
                for i in indices:
                    tally["open-"+key+"-"+str(i)] += 1
        for k, v in choice.items():
            preds[k].append(v)
            if engine is not None:
                preds["route/"+k].append(v if active is None else active)
    assert tally["inputs"] == len(docs)
    return dict(preds), dict(frozen=original, trained=adapted, count=dict(tally), audit=hashof(preds))


def score(preds, items):
    """Items are pairs of queries with the two different clinician proposals."""
    n = len(items)
    assert n == len(preds) and n%2 == 0
    hits = [int(x == r["target"]) for x, r in zip(preds, items, strict=True)]
    outside = [int(x not in r["choices"]) for x, r in zip(preds, items, strict=True)]
    joint = [x*y for x, y in zip(hits[::2], hits[1::2], strict=True)]
    return dict(joint=joint, hit=mean(hits), outside=mean(outside), solved=sum(joint))


def interval(ours, alt, profiles):
    x = np.asarray([a["joint"] for a in ours], dtype=int)
    y = np.asarray([a["joint"] for a in alt], dtype=int)
    assert len(profiles) == x.shape[1] and x.shape == y.shape
    z = x-y
    by_profile = defaultdict(list)
    for tag, m in zip(profiles, z.mean(axis=0), strict=True):
        by_profile[tag].append(m)
    sums, counts = np.array([(sum(v), len(v)) for _, v in sorted(by_profile.items())]).T
    idx = np.random.default_rng(827)
    runs = []
    for _ in range(40):
        a = idx.integers(0, len(counts), (250, len(counts)))
        runs.extend(sums[a].sum(axis=1) / counts[a].sum(axis=1))
    lo, hi = np.quantile(runs, [.025, .975])
    equally = infer(sums/counts)
    return dict(n=len(profiles), profiles=len(counts), seeds=z.mean(axis=1).tolist(),
                delta=z.mean(), lo=lo, hi=hi, equal_profile=equally,
                fixed=int((z>0).sum()), spoiled=int((z<0).sum()))


def run(part, b, c):
    trials = TRIALS if part == "test" else (27,)
    rows, docs = transpose.inputs(part, c)
    items = rows[::2]
    assert all(len(set(row["choices"])) == 2 for row in items)
    for x, y in zip(items[::2], items[1::2], strict=True):
        assert x["group"] == y["group"] and x["target"] != y["target"] and set(x["choices"]) == set(y["choices"])
    profiles = [v["source"] for v in items[::2]]
    values = defaultdict(list)
    costs = {}
    for arm, t in itertools.product(TRAINING, trials):
        result, cost = collect(b, part, c, arm, t, docs)
        costs[f"{arm}-{t}"] = cost
        for policy, answers0 in result.items():
            label = policy if arm == "paired" else policy+"-"+("shuffled" if arm == "shuffle" else "vanilla")
            values[label].append(score(answers0, items))
    assert all(len(v) == len(trials) for v in values.values())
    summary = {k: dict(joint=mean(z["solved"] for z in runs)/len(profiles),
                       per_seed=[z["solved"] for z in runs], hit=mean(z["hit"] for z in runs),
                       outside=mean(z["outside"] for z in runs))
               for k, runs in values.items()}
    comparisons = {k: interval(values[TARGET], values[k], profiles) for k in MATCH}
    for k, obs in comparisons.items():
        assert abs(obs["delta"] - (summary[TARGET]["joint"]-summary[k]["joint"])) < 1e-12
    data = dict(plan=check(), counts=costs, trials=list(trials), scores=summary,
                raw=values, contrasts=comparisons, n=len(profiles), profiles=profiles)
    commit(ROOT / part / f"{b}-{c}.json", data)
    lead = cost_summary(data)
    print(b, part, c, len(profiles), "frozen, updated, mixed, routed, relative savings",
          *(round(100*summary[k]["joint"], 2) for k in ("frozen", "trained", "mix", TARGET)),
          *(round(100*v, 2) for v in lead), flush=True)


def cost_summary(data):
    cells = [data["counts"][f"paired-{t}"]["count"] for t in data["trials"]]
    denom = sum(z["inputs"] for z in cells)
    route = sum(z["routed"] for z in cells)
    count = 2*(denom-route)+sum(z.get("open-confidence", 0) for z in cells)
    return route/denom, sum(x["last-confidence"] for x in cells)/denom, 1-count/(4*denom)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("register", "check", "dev", "test"))
    args = cli.parse_args()
    if args.part == "register":
        commit(ROOT / "study.json", study())
    if args.part == "test":
        for size in SIZES:
            transpose.finish(size)
    if args.part in ("test", "dev"):
        for b, c in itertools.product(SIZES, CONDITIONS):
            run(args.part, b, c)
    else:
        print(check())
