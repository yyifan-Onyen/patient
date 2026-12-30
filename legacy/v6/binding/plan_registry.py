"""Lock the reduced-input study and the forecast of every possible schedule."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import plan_check as pilot
from . import plan_counts as fit
from . import plan_graph as graph
from . import plan_input as data
from . import plan_score as score
from . import title_plan as old
from .assessment import identity
from .freeze import commit, hashof, load

PLAN = fit.HERE / "design.json"
SEAL = fit.HERE / "forecasts.json"
FILES = ("plan_check", "plan_counts", "plan_graph", "plan_input", "plan_score", "plan_registry")


def protocol():
    return dict(
        files={x: identity(Path("binding") / (x + ".py")) for x in FILES},
        prior=old.sealed(),
        origin="Exploratory follow-up. Public test answers, previous month and title exchanges, "
        "noise mechanism, and generator code known. New inputs and labels withheld until registration. "
        "New review of 192 development people and their known event days. Compared an initial unanchored "
        "daily fit with one using the helping marker and three-item reports. Observed development means "
        "for the constrained variants, detected omissions in calendars marked available and refit "
        "the calendar model to permit them before the new generation. Also ran final development "
        "readouts and added a reverse color order as a descriptive sensitivity check.",
        view=list(fit.VIEWS),
        names=list(graph.NAMES),
        training="Two monthly categorical labels per 216 training people, per release, no day labels. "
        "Assume silence pins absence, direct mention of helping another person or a list of three "
        "activities pins presence. Context scores use counts, day of week and monthly totals. "
        "Activity titles discarded. In the calendar view listed events imply activity, a present calendar "
        "without a listed event has a learned offset. No actual partner id enters the procedure.",
        test="Generate 120 batches of 120, 30 per released fit. For every observed initial plan, enumerate "
        "all schedules with the same first 16 dates and the same final-fortnight counts in four strata "
        "(week index by weekend status). A graph edge interchanges two distinct intentions in one stratum. "
        "Record all predicted answers before computing labels. Score both a uniform edge and the original "
        "plan with a single uniform neighbor. A singleton enters single accuracy only. All admissible "
        "edges of a person receive total weight one within each question. Equal weight to the questions. "
        "In the original plan analysis single accuracy uses the original alone. Do not count graph copies "
        "as independent observations.",
        contrasts=score.SCOPE,
        metrics=score.METRICS,
        designs=score.DESIGNS,
        principal="Primary family on the uniform edge designs. Together and Capped versus Mode and their "
        "own independence controls on points for sixfold weighted success, changed, unchanged, and all. "
        "Main endpoint weighted. Changing and unchanged denominators are evaluated by pooling their masses "
        "over people and both questions. No claim of robustness unless the lower bound for weighted gain "
        "is above zero AND the lower bound for unchanged success versus Mode is at least -2 points. "
        "Matched independent variants use product of the same two marginals. Separate families for the "
        "other pairwise checks, and for the observed-plan replication. No claims across families.",
        diagnostic="The expected upper bound and stable constraint hold only for the fitted posterior on a "
        "uniform graph. Equal weight per question and person. The change weight approximates inverse "
        "frequency odds 19590/3402 from earlier, deliberately rounded to six. No clinical utility.",
        weight=graph.CHANGED,
        tolerance=graph.TOLERANCE,
        sweeps=graph.SWEEPS,
        uncertainty="Conditional on the four fits. Joint batch resampling with replacement, separately per fit. "
        "Use 95th percentile (higher) of max absolute deviations centered at observed contrast, divided by "
        "bootstrap SD with ddof=1. A zero spread produces no interval.",
        reps=score.SAMPLES,
        seed=score.SEED,
        stream=hashof(data.streams()),
        batch=data.BATCHES,
        n=data.N,
        fit=[data.use_model(b) for b in range(data.BATCHES)],
    )


def register():
    assert not fit.HERE.exists()
    cfg = protocol()
    fitted = {s: fit.fit(s) for s in data.d.SEEDS}
    commit(PLAN, dict(design=cfg, models=fitted))
    return verify()


@lru_cache(None)
def verify():
    fixed = load(PLAN)
    assert hashof(protocol()) == hashof(fixed["design"])
    assert set(fixed["models"]) == set(data.d.SEEDS)
    return hashof(fixed)


@lru_cache(None)
def model(seed):
    verify()
    return load(PLAN)["models"][seed]


def refit():
    stamp = verify()
    for s in data.d.SEEDS:
        assert hashof(fit.fit(s)) == hashof(model(s))
    return stamp


def collect():
    tag = verify()
    hashes = [hashof(data.record(b, tag)) for b in range(data.BATCHES)]
    assert len(hashes) == len(set(hashes)) == data.BATCHES
    return dict(study=tag, batches=hashes)


@lru_cache(None)
def sealed():
    if not SEAL.is_file():
        raise PermissionError("All forecast files required")
    lock = load(SEAL)
    assert lock == collect()
    return hashof(lock)


def seal():
    assert not SEAL.exists() and not score.ROOT.exists()
    commit(SEAL, collect())
    return sealed()


def test():
    if not PLAN.exists():
        try:
            data.generate(0)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError
    if not SEAL.exists():
        try:
            data.generate(0, score=True)
        except PermissionError:
            pass
        else:
            raise AssertionError
    s = data.d.SEEDS[0]
    params = fit.fit(s)
    stats = []
    for texts, t, event, _slot in pilot.development(s):
        row = data.forecast(texts[0], params, check=True)
        for index in (0, 1):
            answer = data.forecast(texts[index], params)
            assert row["table"] == answer["table"] and row["diagnosis"] == answer["diagnosis"]
        values = score.evaluate(texts[0], row, (event, texts[1], t), True)
        stats.append(values)
    totals = np.stack(stats).mean(4)
    assert totals.shape == (48, 2, 2, len(graph.NAMES), 3, 2)
    rng = np.random.default_rng(118)
    draws = totals[rng.integers(0, len(totals), size=(data.BATCHES, 24))].sum(1)
    result, ci, checks = score.grouped(draws)
    assert np.isfinite(result).all() and result.shape == (2, 2, len(graph.NAMES), 6)
    assert len(ci) == 4 and len(checks) == 4 and all(len(t) == 32 for t in ci.values())
    print("Pilot independent submissions and all schedule labels", len(totals), hashof(checks))
    return hashof(protocol())


if __name__ == "__main__":
    fns = dict(register=register, verify=verify, refit=refit, seal=seal, sealed=sealed, test=test)
    p = ArgumentParser()
    p.add_argument("task", choices=tuple(fns))
    print(fns[p.parse_args().task]())
