"""Register costs, code, data and contrasts before any new panels are generated."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import dual_data as data
from . import dual_score as stats
from . import plan_check as pilot
from . import plan_counts as f
from . import plan_dual as policy
from . import plan_registry as old
from . import plan_replay as replay
from .assessment import identity
from .freeze import commit, hashof, load

PLAN = data.ROOT / "design.json"
SEAL = data.ROOT / "lock.json"
FILES = ("plan_dual", "dual_data", "dual_score", "dual_check", "dual_lock", "plan_replay")


def setup():
    previous = load(replay.HERE / "summary.json")
    assert hashof(previous) == "22d15cade9924cc1144fcc1463e24c5da500e2330c72352cd0ed2e2002b87696"
    assert old.sealed() == "73c6533a968a3889623457da4d230dd7727d6eb12dd42d80b5bc29c3ececf7c3"
    return dict(
        previous=hashof(previous),
        original=old.verify(),
        code={k: identity(Path("binding") / (k + ".py")) for k in FILES},
        rationale="A follow-up designed after seeing the main 14400-person simulation including its holdouts. "
        "An initial per-person budget rejected almost all changes. We tried prices 1 to 6 in a small "
        "development sweep of combined 192 people across four old releases, with a menu of endpoint "
        "and greedy policies. Price 2.25 targeted about one percentage point of expected stable loss in "
        "each view. For the updated solver, program tests and the same development results are known. "
        "In particular, on reports the utility advantage was weak and the quantile control nearly matched it.",
        predictor="Keep all four old fits unchanged. Take the better of a coordinate solution initialized at Mode "
        "and an endpoint-risk solution (polished if necessary). Average edge max-marginals for up to sixteen "
        "rounds. A choice must be feasible, one answer at each schedule shared by all its incident edges. "
        "Compare the true shared-event model to product and shared-quantile couplings with identical marginals. "
        "Bounds apply only to the postulated event posterior averaged over schedule edges.",
        evaluation="Same C2,F1 bins and weighting as the previous trial. No actual peer id or labels during "
        "scoring-policy construction. Uniform within person over eligible edges and equal question masses. "
        "Replication with only the original schedule and one uniform allowed swap. A singleton contributes to "
        "single accuracy only. Ratio of pooled counts with weight six on changed-answer cases is primary. "
        "A second utility uses 2.25 instead of six. Neither weight has a clinical interpretation.",
        success="Primary family one critical value for two views and both designs. Report a robust improvement only if "
        "all four lower limits for weighted improvement over Mode exceed zero and the four lower limits on "
        "stable accuracy change vs Mode are at least -2 pp. A local-budget improvement requires positive "
        "weighted lower limits versus Local cap. A stronger result also requires all four changed lower limits "
        "above zero. Unweighted losses must be reported. No cross-family claim about best method.",
        inference="Resample whole synthetic batches separately within each fixed fit, reusing weights across both "
        "designs and views. Centered max absolute statistic divided by bootstrap SD. Higher empirical 95th "
        "percentile, no interval if SD <= 1e-9 pp. No extrapolation to new training samples, clinical populations "
        "or different instruments. Secondary mechanism and cost-tradeoff families have separate critical values.",
        batch=data.BATCHES,
        people=data.SIZE,
        generators=hashof(data.streams()),
        fit=[data.use(b) for b in range(data.BATCHES)],
        methods=policy.NAMES,
        price=policy.PRICE,
        passes=policy.LIMIT,
        objective=policy.graph.CHANGED,
        draws=stats.DRAWS,
        seed=stats.SEED,
        contrasts=stats.SCOPE,
    )


@lru_cache(None)
def verify():
    doc = load(PLAN)
    assert hashof(doc) == hashof(setup())
    return hashof(doc)


def register():
    assert not data.ROOT.exists()
    commit(PLAN, setup())
    return verify()


def manifest():
    tag = verify()
    files = [hashof(data.read(i, tag)) for i in range(data.BATCHES)]
    assert len(set(files)) == data.BATCHES
    return dict(tag=tag, files=files)


@lru_cache(None)
def sealed():
    if not SEAL.exists():
        raise PermissionError("Missing frozen decision files")
    check = load(SEAL)
    assert check == manifest()
    return hashof(check)


def seal():
    assert not SEAL.exists() and not stats.ROOT.exists()
    commit(SEAL, manifest())
    return sealed()


def test():
    if not PLAN.is_file():
        try:
            data.generate(0)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("No generation before design")
    if not SEAL.is_file():
        try:
            data.generate(0, score=True)
        except PermissionError:
            pass
        else:
            raise AssertionError("No new labels before all decisions")
    fixed = setup()
    s = data.data.SEEDS[0]
    params = old.model(s)
    tot = []
    for j, (pair, ref, days, _) in enumerate(pilot.development(s)):
        z = data.forecast(pair[0], params)
        peer = data.forecast(pair[1], params)
        assert z["forecast"] == peer["forecast"] and z["log"] == peer["log"]
        a, audit = stats.evaluate(pair[0], z, (days, pair[1], ref))
        tot.append(a)
        if j == 0:
            assert audit is not None and len(audit) == len(f.VIEWS)
            v = f.observe(pair[0], "reports")
            x, i = policy.graph.identify(v)
            assert x.n == z["signature"][0] and i == z["signature"][2]
    box = np.stack(tot).mean(4)
    rng = np.random.default_rng(54691)
    example = box[rng.integers(len(box), size=(data.BATCHES, 24))].sum(1)
    values, ci, groups = stats.grouped(example)
    assert values.shape == (2, 2, len(policy.NAMES), 7) and np.isfinite(values).all()
    assert tuple(len(ci[k]) for k in ("main", "coupling", "trade")) == (20, 32, 28)
    print("Development", len(tot), "people, same decisions, bootstrap check", hashof(groups))
    return hashof(fixed)


if __name__ == "__main__":
    ops = dict(test=test, verify=verify, register=register, seal=seal, sealed=sealed)
    p = ArgumentParser()
    p.add_argument("action", choices=tuple(ops))
    print(ops[p.parse_args().action]())
