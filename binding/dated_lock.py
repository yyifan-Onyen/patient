"""Internal, write-once plan for a second generation of synthetic participants.

The official held-out answers have already been studied. Only the new
cohort is prospective. Validation outputs audit batch independence.
"""

import argparse
from functools import lru_cache
from pathlib import Path

from . import dated_cohort as e
from . import dated_predict as f
from . import dated_score as s
from . import multi_plan as source
from .assessment import identity
from .freeze import commit, hashof, load

CODE = (
    "dated_sum",
    "dated_read",
    "dated_fit",
    "dated_meal",
    "dated_month",
    "dated_control",
    "dated_score",
    "dated_cohort",
    "dated_predict",
    "dated_lock",
    "dated_tests",
    "diary_forest",
    "diary_metrics",
    "month_cohort",
    "month_estimate",
    "title_count",
    "title_swap",
    "multi_overlap",
    "plan_input",
    "dual_data",
    "freeze",
    "assessment",
)
PLAN = e.OUT / "plan.json"
BANK = e.OUT / "proof.json"
EDITIONS = e.data.SEEDS


def spec():
    assert len(s.contrasts()) == 28 and len(s.issued()) == 39
    files = {k: identity(str(Path(__file__).with_name(k + ".py"))) for k in CODE}
    return dict(
        version=1,
        preceding=source.verify(),
        files=files,
        editions=list(EDITIONS),
        population=dict(
            generator=e.data.VERSION,
            queries=e.data.NQ,
            prior_keys=len(e.history()),
            keys=hashof(e.streams()),
            people=e.N,
            monthly_events=e.WAVES,
            projections=e.WAVES,
            trials=e.BATCHES,
            edition_for_wave=[e.fit(b) for b in range(e.BATCHES)],
        ),
        origin="After prior diary analyses. Released test performance, template code and faults were known. "
        "Report the released study as exploratory and the next population as conditional simulation.",
        input="A scrubbed English account. Fit on 216 participants, tune on 48, choose one margin cut per model on "
        "96 calibration participants. Refit per edition. The two vote comparators get computed reports. "
        "No per-day targets in fitting. No combined inputs. Thresholds and offsets use reporting conventions.",
        systems=list(f.ARMS),
        primary=f.LOCAL,
        goals="Does fitting day probabilities to coarse answers help beyond the same fixed computations, "
        "a global classifier with their outputs, or thresholding each daily decision?",
        forecasts="Forecast all mixed rows of all 128 new population draws and four previously examined releases. "
        "Require receipts, including hidden readings on all four variants, before generating labels for scoring.",
        intervention="Unseen names replaces training title membership with zero, preserving within-document "
        "matches, without refitting. Without names omits both membership and local title equality "
        "in fitting and prediction. Unseen uses the Local cutoff. No changes to outcomes.",
        principal="Proportion correct among all person-report-question cells. Proportion correct on all four "
        "among person-questions whose answer differs across both possible months and is stable within "
        "each month across its two reports. Compute all answers again on each simulated report. "
        "No filtering on predictions or inferred applicability.",
        simultaneous=dict(
            new=[list(v) for v in s.contrasts()],
            release=[list(v) for v in s.issued()],
            draws=s.NBOOT,
            seed=s.SEED,
            method="Separate 95 percent simultaneous families by maximum absolute centered error "
            "in bootstrap SD units. New population draws within each fixed training edition. "
            "Old participants with editions together. No interval for constant columns.",
        ),
        reference="Release forced accuracy and two F0.5 definitions. Macro conversion matches public scorer. "
        "The count version pools answers and correct answers. Average edition scores equally.",
        descriptive=dict(
            channels=list(e.DAILY),
            methods=list(f.LATENT),
            categories=list(s.DAILY),
            associated=list(s.MAP),
            questions=list(e.data.QUESTIONS),
            new=list(s.INFO),
            scope="Label second and voluntary on actual social days, deliberate on exercise days, "
            "short and outside on the last seven. A low day-error rate is not required for monthly correctness. "
            "The D1 audit examines second events separately from first. A wrong day need not change the answer.",
        ),
        exclusions="None. All inference failures must be fixed and recorded. Generator-specific estimates only.",
    )


def register():
    assert not PLAN.exists() and not BANK.exists() and not f.ROOT.exists() and not s.ROOT.exists()
    commit(PLAN, spec())
    return verify()


@lru_cache(1)
def verify():
    current = spec()
    assert load(PLAN) == current
    return hashof(current)


def seal():
    assert not BANK.exists() and not s.ROOT.exists()
    stamp = verify()
    receipts = {}
    fits = {}
    people = set()
    for b in range(-4, e.BATCHES):
        rec = f.retrieve(b, stamp)
        meta = rec["result"]["training"]
        key = str(b)
        edition = rec["edition"]
        fits.setdefault(edition, set()).add(hashof(meta))
        if b >= 0:
            assert rec["info"]["people"] not in people
            people.add(rec["info"]["people"])
        receipts[key] = dict(file=identity(str(f.path(b))), body=hashof(rec))
    assert len(people) == e.BATCHES and len(receipts) == e.BATCHES + 4
    print("Unique fits by edition", {k: len(v) for k, v in fits.items()}, flush=True)
    commit(BANK, dict(plan=stamp, receipts=receipts, fits={k: sorted(v) for k, v in fits.items()}))
    return sealed()


@lru_cache(1)
def sealed():
    r = load(BANK)
    assert r["plan"] == verify()
    assert len(r["receipts"]) == e.BATCHES + 4
    for b in range(-4, e.BATCHES):
        assert identity(str(f.path(b))) == r["receipts"][str(b)]["file"]
    return hashof(r)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("action", choices=("register", "verify", "seal", "sealed"))
    print(globals()[q.parse_args().action](), flush=True)
