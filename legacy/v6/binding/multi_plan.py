"""Freeze one public-memory benchmark study before any predictions or scores."""

import argparse
from itertools import product
from pathlib import Path

from . import multi_model as model
from . import multi_predict as predict
from . import multi_reference as ref
from . import multi_source as d
from .assessment import identity
from .freeze import commit, hashof, load

ASSETS = d.RUN / "plan.json"
CODE = (
    "multi_source",
    "multi_kernel",
    "multi_diary",
    "multi_daily",
    "multi_events",
    "multi_occurrence",
    "multi_axis",
    "multi_model",
    "multi_reference",
    "multi_predict",
    "multi_plan",
    "multi_precheck",
)
RESAMPLES = 20000
RNG = 76197
PERMUTED = "mean-shuffled"


def contrasts():
    grid = [f"{a}-{b}" for a, b in product((model.ATOMS, "DSNBF"), predict.MODES)]
    return [(model.PRIMARY, v) for v in (model.MARGINAL, PERMUTED, *grid, *predict.FIXED)] + [
        (a, b) for a, b in zip(grid[:2], grid[2:], strict=True)
    ]


def plan():
    assert len(contrasts()) == 18 and len(set(contrasts())) == 18
    return dict(
        code={key: identity(str(Path(__file__).with_name(key + ".py"))) for key in CODE},
        assets=dict(source=d.VERSION, repo=d.OFFICIAL, data=d.DATA, split=hashof(d.resources().ids)),
        reference={s: identity(str(ref.BASE / (s + ".json"))) for s in d.SEEDS},
        inputs="The 18-question answer grid, or an anonymous English render. Four separate 216-person fits. Calibration uses 96 more, for the top-two margin cutoff. The authors' DSNBF follows their full calibration routine.",
        disclosure="Public benchmark. We know published aggregates. Reused development data for designing representations and choosing parameters. Key schedule and roles available from released instructions. No predictions on test documents before this registration.",
        question="Does alignment within time windows help beyond totals or equally sized representations trained after random reassignment?",
        boundary="Report the diary experiment separately from structured answer-grid comparisons. No claims of the same input budget or generality across tasks.",
        primary="Macro forced accuracy, 18 balanced questions, unweighted mean of four seeds. Score unknown responses as wrong.",
        effects=contrasts(),
        uncertainty=dict(
            unit="120 held-out persona IDs, all variants and seeds crossed, resample complete rows jointly.",
            replicates=RESAMPLES,
            seed=RNG,
            family="Absolute maximum standardized centered paired bootstrap over all listed contrasts. Two-sided 95% simultaneous intervals conditional on fitted algorithms and random maps. Zero dispersion is degenerate, omit that interval.",
            sensitivity="Also give within-seed estimates and an alternative bootstrap sampling 120 identities independently within each seed.",
        ),
        ablation="Average correctness across 32 refitted random calendars without averaging prediction scores before argmax. Preserve marginal covariates, ordered blocks and weekend status. Also report three separate probability components, plus the one available archived few-shot trial, as descriptive controls.",
        secondary="Selective macro accuracy, coverage and selective F0.5 via pinned scoring functions, descriptive. Additional breakdowns by query and margin are exploratory.",
        arms={s: predict.variants(s) for s in d.SEEDS},
        registration="Before target access, require output receipts for every listed method and seed. Hash raw inputs and source archives and check software before every phase.",
    )


def verify(register=False):
    spec = plan()
    if register:
        assert not predict.OUT.exists() and not (d.RUN / "unblinded").exists()
        commit(ASSETS, spec)
    assert hashof(load(ASSETS)) == hashof(spec)
    return hashof(spec)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("phase", choices=("write", "verify"))
    print(verify(a.parse_args().phase == "write"), flush=True)
