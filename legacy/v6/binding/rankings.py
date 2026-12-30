"""Selection-aware comparison of the registered questionnaire policies.

The hand parser has knowledge of the question templates. Report it in the
comparison set and provide a separate readout restricted to model policies.
"""

import argparse
from collections import defaultdict
from statistics import mean

from . import forms, positive_eval, rank_range
from .analysis import HERE, verify_holdout, write
from .assessment import TRIALS, identity
from .freeze import commit, design, hashof, load
from .grid import all_runs
from .results import material
from .rules import read_notes
from .sample import OUT

ROOT = OUT / "ranks"
SIZES = (4, 8)
CEILING = "template/parser"


def specification():
    methods = {}
    for b in SIZES:
        cols = {r.method for r in all_runs(b)}
        cols.update("form/" + k for k in forms.POLICIES)
        cols.update("positive/" + k for k in positive_eval.ARMS)
        cols.add(CEILING)
        methods[str(b)] = sorted(cols)
    return dict(
        choices=methods,
        main=hashof(design()),
        positive=hashof(load(positive_eval.ROOT / "assessment.json")),
        unit="patient card",
        metric="main joint",
        draws=10000,
        seed=44327,
        files={k: identity("binding/" + k + ".py") for k in ("rankings", "rank_range", "rules", "analysis")},
    )


def register():
    p = ROOT / "design.json"
    if not p.exists():
        assert not list((OUT / "assessment" / "test").glob("*/*.jsonl"))
    m = specification()
    commit(p, m)
    print("Rank family", hashof(m), [len(v) for v in m["choices"].values()])


def symbolic(part):
    observations = defaultdict(list)
    rows = material(part, "main")
    for i in range(0, len(rows), 4):
        block = rows[i : i + 4]
        correct = []
        for r in block:
            try:
                ans = read_notes(r["history"], r["turn"])
            except (KeyError, IndexError, ValueError, StopIteration, AssertionError):
                ans = None
            correct.append(ans == r["target"])
        observations[block[0]["source"]].append(int(all(correct)))
    assert all(len(y) == 4 for y in observations.values())
    return {k: mean(v) for k, v in observations.items()}


def systems(b, part, expected):
    data = load(HERE / part / f"scores-{b}.json")["data"]["main"]
    extra = forms.ROOT / part / "reports" / str(b) / "main.json"
    if extra.exists():
        data.update({"form/" + k: v for k, v in load(extra).items()})
    other = positive_eval.ROOT / "report" / part / f"{b}-main.json"
    if other.exists():
        data.update({"positive/" + k: v for k, v in load(other)["data"].items()})
    columns = {}
    for name, record in data.items():
        if part == "test":
            assert record["seeds"] == list(TRIALS)
        vals = record["sources"]
        assert abs(record["avg"]["joint"] - mean(vals.values())) < 1.0e-10
        columns[name] = vals
    columns[CEILING] = symbolic(part)
    if part == "test":
        assert sorted(columns) == expected
    else:
        assert set(columns) <= set(expected)
    return columns


def run(part):
    s = specification()
    assert s == load(ROOT / "design.json")
    verify_holdout(part)
    data = {b: systems(b, part, s["choices"][str(b)]) for b in SIZES}
    ids = sorted(data[4][CEILING])
    result = rank_range.board(data, ids, s["draws"], s["seed"])
    result["registration"] = hashof(s)
    result["part"] = part
    for b in SIZES:
        scores = result["scores"][str(b)]
        cohort = {m: v for m, v in scores.items() if m != CEILING}
        top = max(v["mean"] for v in cohort.values())
        for v in cohort.values():
            v["model_gap"] = top - v["mean"]
            v["possible_model_best"] = top - v["mean"] <= result["critical"] + 1.0e-12
        rank = sorted(cohort, key=lambda k: -cohort[k]["mean"])
        print(
            part,
            b,
            len(cohort),
            "model policies, leading group",
            sum(z["possible_model_best"] for z in cohort.values()),
            "parser",
            round(scores[CEILING]["mean"] * 100, 2),
            [(k, round(100 * cohort[k]["mean"], 2)) for k in rank[:4]],
        )
    print("single margin in percentage points", round(100 * result["critical"], 2), result["pairs"], "differences")
    dest = ROOT / f"{part}.json"
    (write if part == "dev" else commit)(dest, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["register", "dev", "test"])
    args = cli.parse_args()
    if args.part == "register":
        register()
    else:
        run(args.part)
