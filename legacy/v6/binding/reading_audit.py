"""Re-score the original draws against alternative assignments of a fact.

On the main grid the two values are both named in each history. Exchange
ownership for the two histories at once. This necessarily reverses both
confirmations and both corrections. Every model uses the same hypothetical
assignment, all three policies for that method included.
"""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from math import prod

from .analysis import cached
from .assessment import TRIALS, K, identity
from .freeze import commit, design, hashof, load, verified
from .grid import experiment
from .reading_bound import reach
from .results import material, record_path, turn_score
from .sample import OUT, seed
from .sensitivity import METHODS

ROOT = OUT / "assignment-sensitivity"
SIZES = (4, 8)
PAIRS = METHODS


def registry():
    return dict(
        plan=hashof(design()), trials=list(TRIALS), draws=K,
        comparisons=list(map(list, PAIRS)), sizes=list(SIZES), condition="main",
        stage="exploratory, collection underway, before both core receipts",
        units=["episode", "profile"], budgets=[0, 1, 5, 10, 25, 100],
        flexibility="each touched profile may reverse any of its four assignments",
        fixed="all 4 cells and all draws, methods and trials share each episode key",
        code={s: identity("binding/"+s+".py") for s in (
            "reading_bound", "reading_audit", "analysis", "assessment", "results", "sensitivity",
            "task", "sample", "grid", "freeze",
        )},
    )


def bind():
    plan = load(ROOT / "study.json")
    assert plan == registry()
    return hashof(plan)


def reverse(r):
    left, right = r["choices"]
    assert left != right and r["target"] in (left, right) and r["claim"] in (left, right)
    target = right if r["target"] == left else left
    assert (target == r["claim"]) != r["match"]
    return r | dict(match=not r["match"], target=target)


@lru_cache(None)
def read(b, part, method, trial):
    run = experiment(b, method, trial)
    answers = record_path(*run.args(part, "main"))
    original = cached(run, part, "main")
    rows = material(part, "main")
    assert len(rows) == len(original["groups"]) * 4
    out = []
    with answers.open() as handle:
        for j, item in enumerate(original["groups"]):
            block = rows[4*j:4*j+4]
            counts = []
            for i, r in enumerate(block, start=4*j):
                alt = reverse(r)
                assert alt["target"] == block[(i % 4) ^ 2]["target"]
                assert (r["source"], r["group"]) == (item["source"], item["episode"])
                points = [0, 0]
                for k in range(K):
                    obs = json.loads(next(handle))
                    assert (obs["idx"], obs["k"], obs["seed"]) == (i, k, seed("samples", part, trial, i, k))
                    scores = [turn_score(obs["text"], obs["finish"], gold, run.mode)[0]["hit"]
                              for gold in (r, alt)]
                    assert scores in ([0, 0], [0, 1], [1, 0])
                    for m in (0, 1):
                        points[m] += scores[m]
                assert points[0] == item["rates"][i % 4] * K
                counts.append(points)
            result = tuple(prod(z) for z in zip(*counts, strict=True))
            assert result[0] == item["joint"] * K**4 and sum(result) <= K**4
            out.append(result)
        assert next(handle, None) is None
    return out, identity(str(answers)), original["metrics"]["joint"]


def summarize(b, part, pair):
    arrays = [[read(b, part, method, t) for t in TRIALS] for method in pair]
    n = len(material(part, "main")) // 4
    unit = K**4 * len(TRIALS)
    by_profile = defaultdict(list)
    episodes = []
    for j, r in enumerate(material(part, "main")[::4]):
        x = [sum(left[0][j][q] - right[0][j][q] for left, right in zip(*arrays, strict=True)) for q in (0, 1)]
        episodes.append((x[0], min(x), max(x)))
        by_profile[r["source"]].append(episodes[-1])
    assert len(by_profile) * 4 == n and all(len(rows) == 4 for rows in by_profile.values())
    profiles = [tuple(map(sum, zip(*v, strict=True))) for v in by_profile.values()]
    results = dict(episode=reach(episodes, unit), profile=reach(profiles, unit*4))
    delta = sum(a[2]-z[2] for a, z in zip(*arrays, strict=True))/len(TRIALS)
    assert all(abs(s["value"]-delta) < 1e-13 for s in results.values())
    assert results["episode"]["envelope"][-1] == results["profile"]["envelope"][-1]
    for i, (lo, hi) in enumerate(results["profile"]["envelope"]):
        assert results["episode"]["envelope"][4*i][0] <= lo <= hi <= results["episode"]["envelope"][4*i][1]
    for granularity, x in results.items():
        print(b, part, *pair, granularity, x["n"], "d", round(100*delta, 3), "flip/drop/confirm",
              x["first_erasure"], x["first_exclusion"], x["minimum_confirmed"],
              "worst at 5%", round(100*x["envelope"][x["n"]//20][0], 3))
    return dict(results=results, records=[[z[1] for z in arr] for arr in arrays], scores=hashof(episodes))


def run(part):
    stamp = bind()
    if part == "test":
        assert verified(("core",))
    result = {str(b): {" vs ".join(pair): summarize(b, part, pair) for pair in PAIRS} for b in SIZES}
    commit(ROOT / f"{part}.json", dict(plan=stamp, results=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("dev", "test", "register", "check"))
    args = parser.parse_args()
    if args.step == "register":
        commit(ROOT / "study.json", registry())
    if args.step in ("test", "dev"):
        run(args.step)
    else:
        print(bind())
