"""Freeze design before new records and require predictions before labels.

No model selection is performed on the new population. All four old
models use their existing release's training and calibration data.
"""

import argparse
from pathlib import Path

import numpy as np

from . import month_cohort as env
from . import month_estimate as stats
from . import month_reader as run
from . import multi_overlap as sim
from . import multi_plan as base
from . import multi_source as d
from .assessment import identity
from .freeze import commit, hashof, load

PLAN = run.OUT / "plan.json"
SEAL = run.OUT / "outputs.json"
SOURCE = (
    "multi_overlap",
    "multi_report",
    "month_cohort",
    "month_reader",
    "month_estimate",
    "month_plan",
    "freeze",
    "assessment",
)
CHECKED = "908ebf31da6fcdd9729ab38625f8d74e244cccaa91f9059e52f5e490d9d08e00"


def specification():
    rec = load(sim.OUT / "diagnostic.json")
    assert hashof(rec) == CHECKED and rec["code"] == identity(sim.__file__)
    assert len(stats.tests()) == 10 and len(run.ARMS) == 36
    return dict(
        preceding=base.verify(),
        audit=CHECKED,
        files={f: identity(str(Path(__file__).with_name(f + ".py"))) for f in SOURCE},
        hypothesis=(
            "When event paths change an answer reproducibly under report generation, does aligning dates "
            "across sources improve four-reading correctness on new trajectories?"
        ),
        design=(
            "Independent follow-up after inspecting released outcomes. Use frozen templates and the current "
            "upstream population implementation. No inference on new records before registration. These are "
            "simulated extensions, not official rankings."
        ),
        trials=env.BATCHES,
        shared=dict(world=2, report=2, persons=env.N, questions=d.QUESTIONS),
        gen=(
            "Generate batches of 480 people, 160 per difficulty. Keep the IDs in the standard test split "
            "(40 per type). Cross two months with two independent projection seeds. Use each projection "
            "seed on both event streams for a person. Recompute reference answers in every cell. No sharing "
            "across different people."
        ),
        keys=[env.cohort_key(i) for i in range(env.BATCHES)],
        repeated=[env.fit(i) for i in range(env.BATCHES)],
        seed_table=hashof(env.stream_map()),
        fitted=(
            "Batch number modulo four maps to original fits. No new labels are used by the readers. Predict "
            "one history at a time, vectorized, shuffled across people. Grid and DSNBF use all computed "
            "votes. Diary readers use English only. Average the 32 shuffled-date control scores after "
            "computing the set indicators."
        ),
        methods=run.ARMS,
        cuts={s: run.cutoffs(s) for s in d.SEEDS},
        targets=(
            "Forced accuracy over every document by question. Four correct answers among person-question "
            "sets that are stable across both reporting streams within each month and differ between "
            "months. Pool eligible units. No exclusions based on model response."
        ),
        checks=(
            "Before scoring, require receipts for all readers and all cohorts. Regenerate all text and "
            "votes, compare digests and row order. Also report all sets, four correct when truth constant, "
            "and two correct for changing or invariant answers on a common report seed, including changing "
            "answers with indistinguishable same-question vote rows."
        ),
        tests=stats.tests(),
        replicates=stats.K,
        seed=stats.RNG,
        uncertainty=(
            "Stratify by the old fit. Resample whole generated cohorts with replacement. Recompute pooled "
            "estimates. Use the 95th percentile of the absolute maximum centered deviation divided by "
            "bootstrap SD over 10 contrasts for two-sided simultaneous intervals. Omit intervals of zero "
            "dispersion. Coverage and on-kept accuracy are secondary. Condition on software, question "
            "inventory, old fits and permutations."
        ),
        success=(
            "Confirm aligned dates only when both primary endpoints improve against both totals and the "
            "mean over random date mappings with simultaneous lower limits above zero. Report vote "
            "baselines separately, even for a reversal."
        ),
    )


def verify(register=False):
    spec = specification()
    if register:
        assert not run.OUT.exists()
        commit(PLAN, spec)
    h = hashof(spec)
    assert hashof(load(PLAN)) == h
    return h


def seal(first=False):
    stamp = verify()
    done = [hashof(run.record(b, stamp)) for b in range(env.BATCHES)]
    z = dict(plan=stamp, receipts=done)
    if first:
        assert not SEAL.exists() and not (run.OUT / "scored").exists()
        commit(SEAL, z)
    assert z == load(SEAL)
    return hashof(z)


def batchfile(b):
    return run.OUT / "scored" / f"{b:02}.json"


def grade(b, h):
    fixed = load(SEAL)
    assert hashof(fixed) == h and fixed["plan"] == hashof(load(PLAN))
    raw = run.record(b, fixed["plan"])
    assert hashof(raw) == fixed["receipts"][b]
    if batchfile(b).exists():
        assert load(batchfile(b))["outputs"] == h
        return
    docs, notes, inv, y = env.generated(b, score=True)
    assert notes == raw["stored"]
    votes = d.encode([q for _, q in docs])[inv].reshape(*env.DIMS, d.NS)
    summary = stats.scores(y, votes, raw["outputs"], inv)
    fingerprints = [hashof(s) for s, _ in docs]
    rec = dict(batch=b, outputs=h, digest=hashof(notes), gold=y.tolist(), totals=summary.tolist(), texts=fingerprints)
    commit(batchfile(b), rec)
    print("Graded", b, hashof(rec), flush=True)


def study():
    h = seal()
    z = []
    docs = set()
    waves = set()
    profiles = set()
    scatter = []
    stamp = hashof(load(PLAN))
    for b in range(env.BATCHES):
        rec = load(batchfile(b))
        assert rec["outputs"] == h and rec["batch"] == b
        r = run.record(b, stamp)["stored"]
        assert rec["digest"] == hashof(r) and np.asarray(rec["gold"]).shape == env.DIMS
        z.append(hashof(rec))
        scatter.append(rec["totals"])
        docs.update(rec["texts"])
        profiles.add(r["people"])
        for a, b0 in r["events"]:
            waves.update((a, b0))
    totals = stats.compare(np.asarray(scatter))
    out = dict(
        outputs=h, scoring=z, unique=dict(documents=len(docs), batches=len(profiles), events=len(waves)), scores=totals
    )
    commit(run.OUT / "results.json", out)
    print("Unique", out["unique"])
    for v in totals["comparisons"]:
        print(v["method"], v["comparison"], v["endpoint"], v["point"], v["interval"])
    print(hashof(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("write", "verify", "seal", "pinned", "grade", "study"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    x = p.parse_args()
    if x.stage in ("write", "verify"):
        print(verify(x.stage == "write"))
    elif x.stage in ("seal", "pinned"):
        print(seal(x.stage == "seal"))
    elif x.stage == "grade":
        locked = seal()
        assert 0 <= x.start < env.BATCHES and 1 <= x.stride <= env.BATCHES
        for b in range(x.start, env.BATCHES, x.stride):
            grade(b, locked)
    elif x.stage == "study":
        study()
