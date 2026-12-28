"""Fix the social-activity question diagnostic after seeing the original results."""

from argparse import ArgumentParser
from functools import lru_cache

import numpy as np

from . import month_plan as earlier
from . import multi_plan as base
from . import title_reader as r
from . import title_score as stats
from . import title_swap as e
from .assessment import identity
from .freeze import commit, hashof, load

PLAN = r.HOME / "plan.json"
SEAL = r.HOME / "all-predictions.json"


def design():
    files = (
        "month_plan",
        "month_cohort",
        "month_reader",
        "multi_overlap",
        "title_count",
        "title_swap",
        "title_reader",
        "title_score",
        "title_tests",
        "title_plan",
    )
    return dict(
        old=base.verify(),
        simulation=earlier.verify(),
        code={s: identity("binding/" + s + ".py") for s in files},
        origin="Observed original benchmark, earlier follow-ups and individual question results. "
        "The generator code revealed a restricted set of spurious activity names. "
        "Tested the first-title hypothesis on training and development. Used 48 development "
        "profiles to check the swap task, including answers, model scores and eligibility. "
        "The new generator stream starts only after registration. Results on released data "
        "are exploratory. No claim about other activity dictionaries or report languages.",
        study="Classify a day by the first name in its social self-report. Treat no activities as negative. "
        "Identify binary types by satisfying the two aggregate answers for each of 216 training "
        "people in each release, using none of the daily event labels. Compare a training calendar "
        "lexicon with no QA supervision, the last or any name, self reports, observed calendars, "
        "the two diary readers and both computed grid readers. No latent person features or test "
        "neighbors. Ablate title support by mapping first names rejected by the fit onto retained "
        "names, then check a rule using the calendar if available and self-report presence otherwise.",
        dictionaries={s: r.c.learn(s) for s in r.d.SEEDS},
        arms=r.ARMS,
        names=r.c.FOCUS,
        prior="Registered Same dates reader retained on the other 16 tasks. "
        "Measure before/after forced answers only. This is an overlay using knowledge of the generator, "
        "not a new, identically budgeted entry in the earlier comparisons or abstention study.",
        fresh="96 new batches of 120 people, equally assigned to the four original training releases. "
        "Recompute labels with official code only after predicting all original and changed documents. "
        "Exchange a single social plan between two of the last fourteen days within half-window and "
        "weekend stratum. Select uniformly from distinct-intent pairs without answers or other reports. "
        "If none, include the original in single accuracy only. Paired score requires two correct "
        "answers to two documents in isolation. For changed cases this is exactly four correct replies "
        "under either claim with deterministic compare-after-recall. No dialogue generation.",
        seeds=hashof(e.streams()),
        groups=e.BATCHES,
        units=e.N,
        metrics=stats.COMPONENTS,
        uncertainty="For the four published versions resample the 120 shared identities, all 8 labels together. "
        "For new data resample the 96 independent batches, together across both questions. "
        "Within each sample retain original observation counts in every denominator. In each family "
        "use the max absolute centered difference divided by bootstrap SD, quantile .95 higher. "
        "No interval for zero empirical spread. Group by identical raw votes and by question row for "
        "descriptive checks only. Do not treat the old benchmark as another confirmation.",
        family1="First minus each comparator pooling C2 and F1, plus full 18 question difference over Same dates.",
        family2=stats.ENDPOINTS,
        comparators=stats.BASELINES,
        primary=stats.ESTIMAND,
        repeats=stats.REPS,
        randomness=stats.SEED,
    )


@lru_cache(None)
def verify():
    before = load(PLAN)
    assert hashof(before) == hashof(design())
    return hashof(before)


def register():
    assert not r.HOME.exists()
    commit(PLAN, design())
    return verify()


def links():
    fixed = verify()
    rows = [hashof(r.record(b, fixed)) for b in range(-4, e.BATCHES)]
    assert len(rows) == len(set(rows)) == 100
    return dict(stamp=fixed, records=rows)


@lru_cache(None)
def sealed():
    if not SEAL.exists():
        raise PermissionError("Must complete and lock all 100 forecast files")
    before = load(SEAL)
    assert before == links()
    return hashof(before)


def seal():
    assert not SEAL.exists() and not stats.RESULT.exists()
    commit(SEAL, links())
    return sealed()


def test():
    try:
        e.batch(0, score=True)
    except PermissionError:
        pass
    else:
        raise RuntimeError("labels visible")
    rng = np.random.default_rng(142)
    sims = []
    for _ in range(e.BATCHES):
        y = rng.integers(4, size=(e.N, 2, 2))
        shared = rng.random(e.N) < 0.25
        valid = rng.random(e.N) < 0.9
        y[~valid, 1] = y[~valid, 0]
        same = shared[:, None] | (rng.random((e.N, 2)) < 0.4)
        methods = {k: rng.integers(4, size=y.shape) for k in r.ARMS}
        for k in (r.DS, r.GRID):
            methods[k][shared, 1] = methods[k][shared, 0]
        methods["Visible"] = methods["First"].copy()
        sims.append(stats.effects(y, methods, valid, shared, same))
    doc = stats.aggregate(np.asarray(sims))
    assert len(doc["intervals"]["methods"]) == 27
    assert doc["intervals"]["methods"]["Visible/switch"]["interval"] is None
    for label in stats.BASELINES:
        for name in stats.ENDPOINTS:
            q = doc["intervals"]["methods"][label + "/" + name]
            np.testing.assert_allclose(
                q["percentage"],
                doc["methods"]["First"][name]["percentage"] - doc["methods"][label][name]["percentage"],
                atol=1.0e-10,
            )
    print("Simulation", hashof(doc), flush=True)
    return hashof(design())


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("register", "verify", "test", "seal", "sealed"))
    print(
        {"register": register, "verify": verify, "test": test, "seal": seal, "sealed": sealed}[p.parse_args().action]()
    )
