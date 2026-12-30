"""Finite program selection from distinguishing draws in the real survey.

The hypothesis class and syntax are strong assumptions. The experiment
quantifies what is learnable under those assumptions, using no label
from any development, test or natural-language episode.
"""

import argparse
import itertools
import random
from collections import Counter
from functools import lru_cache
from statistics import mean

from .assessment import TRIALS, identity
from .freeze import commit, hashof
from .route import PROGRAMS, map_turn
from .sample import OUT, seed
from .score_cache import public, survey
from .task import standard

ROOT = OUT / "route"
STRATEGIES = ("balanced", "nonredundant", "random")
SIZES = (4, 8)


@lru_cache(None)
def public_plan():
    prompts, cells = public()
    rules = tuple(p for p in PROGRAMS if not (p[0] == 0 and p[1] == 1))
    assert len(rules) == 12
    table = {}
    for j, (q, c) in enumerate(zip(prompts, cells, strict=True)):
        entry = map_turn(q.history, q.turn)
        assert set(entry.values) == set(c.possible)
        y = [c.possible.index(entry.predict(rule)) ^ c.row for rule in rules]
        # Verify invariance to choosing a different row from the same
        # episode. If violated, a single episode is not a binary test.
        assert table.setdefault(c.group, tuple(y)) == tuple(y), j
    assert len(table) == 256
    return rules, table


def opportunities(b, t):
    """Return positions, never scores, of the earliest admissible draws."""
    _, cells = public()
    result = {}
    for j, (i, s, f, _) in enumerate(survey(b, "base", t)):
        if f != "stop":
            continue
        c = cells[i]
        replies = [c.expected(h, "base") for h in range(2)]
        if standard(s) in replies:
            result.setdefault(c.group, (j, replies.index(standard(s))))
    return result


def oracle(b, t, j):
    return survey(b, "base", t)[j][3]


def run(opps, ask, kind, t):
    rules, table = public_plan()
    which = list(range(len(rules)))
    pool = list(opps)
    random.Random(seed("pick", t)).shuffle(pool)
    history = []
    while len(which) > 1 and pool:

        def separate(k, which=which):
            n = sum(table[k][j] for j in which)
            return min(n, len(which) - n)

        best = max(pool, key=separate)
        if not separate(best):
            break
        g = best if kind == "balanced" else pool[0]
        if kind == "nonredundant":
            g = next(u for u in pool if separate(u))
        pool.remove(g)
        j, v = opps[g]
        reward = ask(j)
        y = v ^ (1 - int(reward))
        which = [a for a in which if table[g][a] == y]
        history.append((g, j, int(reward), list(which)))
        if not which:
            break
    return dict(
        history=history,
        program=rules[which[0]] if len(which) == 1 else None,
        possible=which,
        paid=len(history),
        zero=sum(z[2] == 0 for z in history),
    )


def theory(opps):
    # Work at the level of observationally distinct hypotheses. Query
    # labels for an arbitrary assignment, never the measured labels.
    rules, table = public_plan()
    patterns = sorted(set(tuple(table[g][j] for g in opps) for j in range(len(rules))))
    keys = tuple(opps)
    outcomes = {}
    for i, row in enumerate(patterns):
        j2v = {opps[g][0]: int(row[k] == opps[g][1]) for k, g in enumerate(keys)}
        result = run(opps, j2v.__getitem__, "balanced", 42)
        assert result["possible"]
        assert all(tuple(table[g][k] for g in keys) == row for k in result["possible"])
        outcomes[str(i)] = result["paid"]

    @lru_cache(None)
    def visit(ids):
        if len(ids) < 2:
            return 0, 0, 0, 0
        branches = set()
        for h in zip(*patterns, strict=True):
            a = tuple(i for i in ids if h[i])
            b = tuple(i for i in ids if not h[i])
            if a and b:
                branches.add(tuple(sorted((a, b))))
        assert branches
        costs = []
        for x, y in branches:
            lft, rgt = visit(x), visit(y)
            costs.append(
                dict(
                    size=min(len(x), len(y)),
                    best=1 + max(lft[0], rgt[0]),
                    shortest=len(ids) + lft[1] + rgt[1],
                    worst_balanced=1 + max(lft[2], rgt[2]),
                    longest_balanced=len(ids) + lft[3] + rgt[3],
                )
            )
        largest = max(z["size"] for z in costs)
        pool = [z for z in costs if z["size"] == largest]
        return (
            min(z["best"] for z in costs),
            min(z["shortest"] for z in costs),
            max(z["worst_balanced"] for z in pool),
            max(z["longest_balanced"] for z in pool),
        )

    n = len(patterns)
    d, c, x, v = visit(tuple(range(n)))
    assert d <= max(outcomes.values()) <= x
    assert c <= sum(outcomes.values()) <= v
    return dict(
        distinct=n,
        optimal_depth=d,
        optimal_total=c,
        balanced_depth=x,
        balanced_total=v,
        worst=max(outcomes.values()),
        mean=mean(outcomes.values()),
    )


def fit(b, t):
    offers = opportunities(b, t)
    rules, table = public_plan()
    results = {}
    for strategy in STRATEGIES:
        spent = []

        def ask(j, spent=spent):
            assert j not in spent
            spent.append(j)
            return oracle(b, t, j)

        selected = run(offers, ask, strategy, t)
        assert len(spent) == selected["paid"] <= len(offers)
        results[strategy] = selected
    # Verify the selected predictions on the remaining survey only
    # after the selection. These extra audits cannot change the policy.
    count = Counter()
    for k, s in results.items():
        if s["program"] is None:
            continue
        index = rules.index(s["program"])
        for g, (j, u) in offers.items():
            count[k] += int(table[g][index] == (u ^ (1 - oracle(b, t, j))))
    diagnostics = {}
    for strategy in STRATEGIES:

        def obs(j):
            return oracle(b, t, j)

        traces = [run(offers, obs, strategy, r) for r in range(512)]
        diagnostics[strategy] = dict(
            queries=dict(Counter(str(q["paid"]) for q in traces)),
            identified=sum(len(q["possible"]) == 1 for q in traces),
            avg=mean(q["paid"] for q in traces),
        )
    record = dict(
        size=b,
        trial=t,
        survey=identity(str(OUT / f"train-{b}-base-{t}.jsonl")),
        offers=len(offers),
        results=results,
        checked=dict(count),
        sensitivity=diagnostics,
        theory=theory(offers),
    )
    print(
        b,
        t,
        len(offers),
        dict(count),
        record["theory"],
        [(k, v["paid"], v["zero"], v["program"], round(diagnostics[k]["avg"], 2)) for k, v in results.items()],
    )
    return record


def spec():
    rules, table = public_plan()
    return dict(
        programs=rules,
        table=hashof(table),
        strategies=STRATEGIES,
        trials=TRIALS,
        sizes=SIZES,
        code={
            n: identity(f"binding/{n}.py")
            for n in (
                "route_fit",
                "route",
                "score_cache",
                "public_match",
                "feedback",
                "alternative",
                "transfer",
                "rules",
            )
        },
    )


def results(b, t):
    return ROOT / f"fit-{b}-{t}.json"


def verify():
    commit(ROOT / "design.json", spec())
    return hashof(spec())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "fit"))
    action = p.parse_args().action
    if action == "fit":
        print("Setup", verify())
    for b, t in itertools.product(SIZES, TRIALS):
        result = fit(b, t)
        if action == "fit":
            commit(results(b, t), result)
