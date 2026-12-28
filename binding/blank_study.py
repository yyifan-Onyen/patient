"""An exploratory word-recovery policy fit only from the masked survey.

Keep this separate from the original selection comparisons and ranking family.
No test replies can be read until both original core and transfer blocks close.
"""

import argparse
import itertools
from collections import Counter
from functools import lru_cache

from .assessment import TRIALS, identity
from .blank_path import BUDGET, detect, learn, matches, predict
from .freeze import OUT, SIZES, commit, design, hashof, load
from .involution import Input
from .task import cases
from .transpose import CONDITIONS, inputs

ROOT = OUT / "masked-structure"
ORDERS = ("QD", "DQ", "LQD", "LDQ", "LGL", "GL", "ALDQ", "ALQD", "ADQ", "AQD", "LG", "ALGD", "AGL")
LEAD = "LDQ"
VARIANTS = ("select", "strict", "context")
BACKUPS = ("recall/paired", "recall/shuffle", "recall/uniform", "frozen/recall")


@lru_cache(None)
def build(b, t):
    d = learn(b, t)
    assert d["receipt"]["n"] == BUDGET
    survey = OUT / f"train-{b}-recall-{t}.jsonl"
    code = identity("binding/blank_path.py")
    return d, dict(rule=d, scores=identity(str(survey)), code=code, b=b, t=t)


def public(doc):
    # The selector sees even less than the neural recall prompt.
    return doc.history, doc.query


def predict_all(rule, docs):
    replies = []
    for d in docs:
        h, q = public(d)
        replies.append(dict(
            select=predict(rule, h, q, LEAD),
            strict=predict(rule, h, q, LEAD, True),
            context=predict(rule, h, q, "QD"),
        ))
    return replies


def training():
    by_trial = {}
    for b, t in itertools.product(SIZES, TRIALS):
        rule, info = build(b, t)
        by_trial[f"{b}-{t}"] = rule
        commit(ROOT / "fits" / f"{b}-{t}.json", info)
        print(b, t, rule["weights"], rule["counts"], rule["receipt"]["hits"], flush=True)
    same = ("frames", "weights", "variants")
    assert all(len({v[field] for v in by_trial.values()}) == 1 for field in same)
    # Only descriptive calculation on available tuning data. No new RL configuration.
    table = {}
    for phase, alt in (("train", False), ("tune", False), ("tune", True)):
        rows = cases(phase, paraphrase=alt)
        table[f"{phase}-{alt}"] = scores = {}
        for z in rows:
            h, q = z["history"], z["query"]
            assert not any(a.signature in rule["frames"] for a in detect(h, q)) or matches(q, rule["frames"])
        for order in ORDERS:
            ok = [predict(rule, r["history"], r["query"], order) == r["target"] for r in rows]
            scores[order] = dict(records=len(rows), correct=sum(ok),
                                 joint=sum(all(ok[i:i+4]) for i in range(0, len(ok), 4)))
        print(phase, alt, {k: v["joint"] for k, v in scores.items()}, flush=True)
    commit(ROOT / "tuning.json", table)


def plan():
    code = ("blank_path blank_study blank_replay involution site_model path_kernel path_vote relative_path route "
            "results assessment transfer task grid transpose alternative sample curriculum diagnostics")
    return dict(
        files={k: identity("binding/" + k + ".py") for k in code.split()},
        registry=hashof(design()), leading=LEAD,
        readers=BACKUPS, operating_points=VARIANTS, evaluations=CONDITIONS, trials=TRIALS,
        first_measure="original joint product of eight per-cell samples",
        main_comparisons=["select+paired vs paired", "select+paired vs select+frozen",
                          "select+paired vs select+shuffle", "select+paired vs strict+paired"],
        correction="exploratory intervals, no new significance claims",
        initial=BUDGET, training=96 * 256, sweeps=ORDERS,
        tuning=identity(str(ROOT / "tuning.json")),
        fits={f"{b}-{t}": identity(str(ROOT / "fits" / f"{b}-{t}.json"))
              for b, t in itertools.product(SIZES, TRIALS)},
        note="New diagnostic after core training, basic development analyses and during sealed inference.",
    )


@lru_cache(None)
def locked():
    receipt = load(ROOT / "study.json")
    assert hashof(receipt) == hashof(plan())
    return hashof(receipt)


def preview():
    rule, _ = build(4, 27)
    for c in CONDITIONS:
        rows, docs = inputs("dev", c)
        predictions = predict_all(rule, docs)
        # Major part of the program is intentionally insensitive to changes in role description.
        assert predictions == predict_all(rule, [Input("", "", d.history, d.query) for d in docs])
        out = {}
        for k in VARIANTS:
            a = [v[k] for v in predictions]
            ok = [z == r["target"] for z, r in zip(a, rows[::2], strict=True)]
            out[k] = (sum(all(ok[i:i+2]) for i in range(0, len(ok), 2)), a.count(None))
        print(c, len(docs) // 2, out, flush=True)
        print(dict(Counter(matches(d.query, rule["frames"]) for d in docs)), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("fit", "preview", "register", "check"))
    a = cli.parse_args()
    if a.action == "fit":
        training()
    if a.action == "preview":
        preview()
    if a.action == "register":
        commit(ROOT / "study.json", plan())
    if a.action in ("register", "check"):
        print(locked())
