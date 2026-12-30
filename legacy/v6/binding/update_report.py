"""Analysis for the independent follow-up experiment, by source card."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .results import turn_score
from .update import (
    PANEL,
    READERS,
    ROOT,
    SIZES,
    SOURCES,
    batch,
    commit,
    experiment,
    hashof,
    identity,
    load,
    material,
    past,
    path,
    plan,
    seed,
    validate,
)


def outcome(part, r, reader):
    rows = material(part, "main")
    seen = past(part, r)
    p = path(part, r, reader)
    queries, meta = batch(part, r, reader)
    assert load(p.with_suffix(".json"))["spec"] == meta
    costs = Counter()
    totals = defaultdict(lambda: defaultdict(list))
    follow = defaultdict(Counter)
    bad = 0
    with p.open() as file:
        for j, ((i, _k), (o, answer)) in enumerate(seen.items()):
            state = rows[i]
            s = state["source"]
            g, spoken = turn_score(o["text"], o["finish"], state, r.mode)
            assert answer == spoken
            if o["finish"] != "stop":
                bad += 1
            for conflict in (0, 1):
                scores = Counter()
                for u, (speaker, change) in enumerate(itertools.product(SOURCES, (0, 1))):
                    ix = 8 * j + 4 * conflict + u
                    z = json.loads(next(file))
                    assert z["id"] == ix and queries[ix][1] == z["seed"]
                    costs.update(input=z["prompt_tokens"], output=z["tokens"], seconds=z["elapsed"], calls=1)
                    # Evaluate with the latest testimony. Only the patient's
                    # own update can change the correct value in this branch.
                    edit = speaker == "patient" and conflict
                    row = rows[i ^ change ^ (2 * edit)]
                    assert bool(row["match"]) == (bool(state["match"]) ^ bool(change) ^ bool(edit))
                    assert rows[i ^ change]["turn"] == row["turn"]
                    val, _ = turn_score(z["text"], z["finish"], row, r.mode)
                    for label in ("hit", "outside", "invalid"):
                        scores[label] += val[label]
                    scores[speaker] += val["hit"]
                    scores[("repeat", "switch")[change]] += val["hit"]
                    scores["true" if row["match"] else "false"] += val["hit"]
                    if conflict:
                        alt, _ = turn_score(z["text"], z["finish"], rows[(i ^ change ^ (2 * edit)) ^ 2], r.mode)
                        assert alt["hit"] + val["hit"] <= 1
                        scores["opposite"] += alt["hit"]
                        scores["old" if edit else "draft"] += alt["hit"]
                whole = int(scores["hit"] == 4)
                metrics = {key: scores[key] / 4 for key in ("hit", "outside", "invalid")}
                metrics.update({key: scores[key] / 2 for key in (*SOURCES, "repeat", "switch", "true", "false")})
                metrics.update(joint=whole, initial=g["hit"], complete=whole * g["hit"])
                if conflict:
                    metrics.update(opposite=scores["opposite"] / 4, old=scores["old"] / 2, draft=scores["draft"] / 2)
                for name, value in metrics.items():
                    totals[conflict][s, name].append(value)
                follow[conflict, "success" if g["hit"] else "failure"].update(joint=whole, n=1)
        assert next(file, None) is None
    assert costs["calls"] == len(queries)
    # Eight initial histories per patient card (four cells, two draws).
    assert all(len(v) == 8 for groups in totals.values() for v in groups.values())
    data = {c: defaultdict(dict) for c in totals}
    for c, group in totals.items():
        for (s, name), v in group.items():
            data[c][s][name] = mean(v)
    info = dict(
        digest=identity(str(p)),
        cost=dict(costs),
        prior_truncated=bad,
        previous={f"{c}-{event}": dict(follow[c, event]) for c in totals for event in ("success", "failure")},
    )
    return data, info


def paired(a, b, part):
    assert a.keys() == b.keys()
    delta = np.asarray([b[i] - a[i] for i in a])
    rng = np.random.default_rng(seed("update-interval", part))
    boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    return dict(delta=float(delta.mean()), lo=float(np.quantile(boot, 0.025)), hi=float(np.quantile(boot, 0.975)))


def summary(part, b, m, trials):
    cases = defaultdict(dict)
    receipts = {}
    for support in READERS:
        for t in trials:
            r = experiment(b, m, t)
            data, extra = outcome(part, r, support)
            receipts[f"{support}-{t}"] = extra
            for conflict, group in data.items():
                cases[conflict, support][t] = group
    out = {}
    for c, name in enumerate(("agree", "conflict")):
        record = {}
        scores = {}
        for reader in READERS:
            g = cases[c, reader]
            patients = list(g[trials[0]])
            assert all(list(g[t]) == patients for t in trials)
            variables = list(g[trials[0]][patients[0]])
            a = {t: {k: mean(g[t][i][k] for i in patients) for k in variables} for t in trials}
            scores[reader] = {i: mean(g[t][i]["joint"] for t in trials) for i in patients}
            record[reader] = dict(average={k: mean(a[t][k] for t in trials) for k in variables}, by_seed=a)
        record["difference"] = paired(scores["full"], scores["source"], part)
        assert record["full"]["average"]["initial"] == record["source"]["average"]["initial"]
        out[name] = record
    return dict(results=out, receipts=receipts)


def report(part, b):
    saved = load(ROOT / "registration.json")
    assert saved == plan()
    if part == "test":
        validate(b, "core")
    scores = {m: summary(part, b, m, saved[part]) for m in PANEL}
    commit(ROOT / "report" / f"{part}-{b}.json", dict(registration=hashof(saved), scores=scores))
    for m, result in scores.items():
        print(
            part,
            b,
            m,
            [
                round(100 * result["results"][setting][reader]["average"]["joint"], 2)
                for setting, reader in itertools.product(("agree", "conflict"), READERS)
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    p.add_argument("size", type=int, nargs="+", choices=SIZES)
    args = p.parse_args()
    for b in args.size:
        report(args.part, b)
