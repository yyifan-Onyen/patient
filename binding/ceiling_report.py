"""A population diagnostic and a separately labelled eight-draw sensitivity."""

import argparse
import itertools
import json
from collections import Counter
from statistics import mean

from . import ceiling, freeze, hedge, transpose
from . import hedge_report as original
from .assessment import TRIALS, K, identity
from .grid import experiment
from .involution import visible
from .results import material, record_path, score, turn_score
from .sample import seed

ROOT = original.ROOT / "ceiling"
SAMPLED = tuple(
    f"{m}/{a}" for m, a in itertools.product(("base", "recall"), ("paired", "shuffle", "vanilla", "uniform"))
)


def definition():
    return dict(
        experiment=freeze.hashof(original.definition()),
        files={x: identity("binding/" + x + ".py") for x in ("ceiling", "test_ceiling", "ceiling_report")},
        banks=["committee", "eligible"],
        sampled=SAMPLED,
        panels=transpose.CONDITIONS,
        sizes=transpose.SIZES,
        samples=K,
        seeds=TRIALS,
        outcomes=("joint", "bounded", "unbounded"),
        sensitivity=("ordinary", "minimum of two unbiased estimates", "direct substitution"),
    )


def register():
    stamp = definition()
    f = ROOT / "registration.json"
    if not f.exists():
        assert not list((freeze.OUT / "assessment" / "test").rglob("*.jsonl"))
    freeze.commit(f, stamp)
    print("Ceiling", freeze.hashof(stamp), flush=True)


def aggregate(xs):
    assert xs
    return {m: mean(d[m] for d in xs) for m in xs[0]}


def bank_entries(rows, claims, inputs):
    assert len(rows) == len(inputs["raw"]) == len(claims)
    groups = []
    support = Counter()
    for start in range(0, len(rows), 4):
        dist = {}
        for ix in (start, start + 2):
            # Each policy gets the very same masked prompt on both assertions.
            assert inputs["raw"][ix] == inputs["raw"][ix + 1]
            assert rows[ix]["target"] == rows[ix + 1]["target"]
            count = hedge.sample_bank(inputs["raw"][ix])
            n = len(count.raw)
            assert count.valid == 1.0
            support[n] += 1
            y = rows[ix]["target"]
            i = ix + int(not rows[ix]["match"])
            j = ix + int(rows[ix]["match"])
            assert claims[i] == y and claims[j] != y
            for variant, apply in (("base", False), ("shift", True)):
                a = count.response(claims[i], apply).get(y, 0.0)
                b = count.response(claims[j], apply).get(y, 0.0)
                # The finite support comparison uses only the number of
                # distinct words actually supported by the prediction bank.
                if not apply:
                    assert a == b
                scores = dict(joint=a * b, bounded=ceiling.capped(a, b, max(2, n)), unbounded=ceiling.capped(a, b))
                assert scores["unbounded"] <= scores["bounded"] + 1.0e-12 <= scores["joint"] + 2.0e-12
                for name, value in scores.items():
                    key = f"{variant}_{name}"
                    dist[key] = dist.get(key, 1.0) * value
                for name, value in (("confirmation", a), ("correction", b)):
                    key = f"{variant}_{name}"
                    dist[key] = dist.get(key, 0.0) + value / 2
        assert dist["shift_joint"] >= dist["base_joint"] - 1.0e-12
        groups.append(dist)
    return dict(
        summary=aggregate(groups), sources=[r["source"] for r in rows[::4]], groups=groups, support=dict(support)
    )


def sample_entries(rows, part, run):
    path = record_path(run.name, run.mode, part, "main", run.trial)
    if not path.exists() and part == "dev":
        return None
    counts = []
    with path.open() as f:
        for j, row in enumerate(rows):
            hits = []
            for k in range(K):
                y = json.loads(next(f))
                assert y["idx"] == j and y["k"] == k and y["seed"] == seed("samples", part, run.trial, j, k)
                hits.append(turn_score(y["text"], y["finish"], row, run.mode)[0]["hit"])
            counts.append(sum(hits))
        assert not f.read()
    keys = ("ordinary", "lower", "plugin")
    groups = []
    for start in range(0, len(rows), 4):
        obs = []
        for ix in (start, start + 2):
            assert rows[ix]["match"] != rows[ix + 1]["match"]
            x, y = counts[ix : ix + 2][:: 1 if rows[ix]["match"] else -1]
            obs.append(ceiling.finite(x, y, K))
        groups.append(dict(zip(keys, (a * b for a, b in zip(*obs, strict=True)), strict=True)))
    summary = aggregate(groups)
    reference = score(run.name, run.mode, part, "main", run.trial)["metrics"]["joint"]
    assert abs(summary["ordinary"] - reference) < 1.0e-12
    return dict(summary=summary, sources=[r["source"] for r in rows[::4]], groups=groups, parent=identity(str(path)))


def banks(part, b, condition):
    rows = material(part, condition)
    claims = original.check(rows, condition)
    uniform = dict(raw=[visible(r, condition).candidates() for r in rows])
    result = dict(eligible=bank_entries(rows, claims, uniform), committee={})
    for t in TRIALS:
        vote = original.committee(rows, part, b, t, condition)
        if vote is not None:
            result["committee"][str(t)] = bank_entries(rows, claims, vote)
    if part == "test":
        assert len(result["committee"]) == len(TRIALS)
    if result["committee"]:
        stats = aggregate([r["summary"] for r in result["committee"].values()])
        fields = ("base_joint", "shift_joint", "shift_bounded", "shift_unbounded")
        print(part, b, condition, len(result["committee"]), *[round(100 * stats[k], 2) for k in fields], flush=True)
    return result


def report(part):
    register()
    assert original.verify(part)
    for b in transpose.SIZES:
        readings = {c: banks(part, b, c) for c in transpose.CONDITIONS}
        sampled = {}
        rows = material(part, "main")
        for name in SAMPLED:
            entries = {}
            for t in TRIALS:
                computed = sample_entries(rows, part, experiment(b, name, t))
                if computed:
                    entries[str(t)] = computed
            if part == "test":
                assert len(entries) == len(TRIALS)
            sampled[name] = entries
        data = dict(design=freeze.hashof(definition()), banks=readings, sample=sampled)
        if part == "test":
            freeze.commit(ROOT / part / f"{b}.json", data)
        else:
            freeze.commit(ROOT / part / f"{b}-{freeze.hashof(data)[:16]}.json", data)
        print(part, b, freeze.hashof(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register", "dev", "test"))
    a = p.parse_args()
    if a.phase == "register":
        register()
    else:
        report(a.phase)
