"""Freeze a position-only diagnostic using already charged direct survey rewards."""

import argparse
from collections import defaultdict
from statistics import mean

from . import locate, site_model
from .assessment import TRIALS, identity
from .diagnostics import infer
from .freeze import commit, hashof, load, verified
from .locate_results import measure
from .sample import OUT
from .transpose import inputs

ROOT = locate.ROOT / "linear"
METHODS = ("first", "last", *site_model.KINDS)


def plan():
    used = (
        "site_model",
        "site_result",
        "locate",
        "erased",
        "locate_results",
        "witness_report",
        "diagnostics",
        "propagate",
        "results",
        "transfer",
        "transpose",
    )
    source = {f"{b}-{t}": identity(str(OUT / f"train-{b}-base-{t}.jsonl")) for b in locate.SIZES for t in TRIALS}
    return dict(
        parent=locate.locked(),
        methods=list(METHODS),
        seeds=list(TRIALS),
        nested=[["pattern", "rank"], ["surface", "pattern"]],
        cost=8192,
        note="secondary exploration after first and last on dev, before fitted models or their evaluations",
        surveys=source,
        scripts={k: identity("binding/" + k + ".py") for k in used},
    )


def registered():
    saved = load(ROOT / "plan.json")
    assert saved == plan()
    return hashof(saved)


def file(b, t):
    return ROOT / "fit" / f"{b}-{t}.json"


def fit(b):
    version = registered()
    for trial in TRIALS:
        path = file(b, trial)
        if path.exists():
            assert load(path)["plan"] == version
            continue
        data = site_model.fit(b, trial)
        print(
            b,
            trial,
            data["manifest"]["usable"],
            [(k, v["features"], v["steps"], round(v["gradient"], 6)) for k, v in data["models"].items()],
            flush=True,
        )
        commit(path, data | dict(plan=version))


def destination(part, b, c):
    return ROOT / part / str(b) / (c + ".json")


def evaluate(part, b):
    if part == "test":
        verified(blocks=("core",))
    lock = registered()
    fits = [load(file(b, t)) for t in TRIALS]
    for fit_, t in zip(fits, TRIALS, strict=True):
        assert (fit_["size"], fit_["seed"], fit_["plan"]) == (b, t, lock)
    for c in locate.WRAPS:
        rows, docs = inputs(part, c)
        forecasts = [site_model.predict(fits, h) for h in docs]
        trials = []
        for j, t in enumerate(TRIALS):
            labels = {k: [d[j][k] for d in forecasts] for k in METHODS}
            cases = measure(rows, docs, labels)
            assert all(z["methods"][k]["same"] for z in cases for k in METHODS[:-1])
            trials.append(dict(seed=t, outputs=hashof(labels), cases=cases))
        mc = trials[0]["cases"][0]["methods"]["rank"]
        across = {k: {m: [mean(i["methods"][k][m] for i in v["cases"]) for v in trials] for m in mc} for k in METHODS}
        contrasts = {}
        for x, y in plan()["nested"]:
            diffs = defaultdict(list)
            for run in trials:
                for item in run["cases"]:
                    values = item["methods"]
                    diffs[item["source"]].append(values[x]["joint"] - values[y]["joint"])
            contrasts[x + " vs " + y] = infer([mean(vals) for _, vals in sorted(diffs.items())])
        print(
            part,
            b,
            c,
            *[round(mean(v["joint"]) * 100, 2) for v in across.values()],
            "stable",
            round(mean(across["surface"]["same"]) * 100, 2),
            flush=True,
        )
        commit(
            destination(part, b, c),
            dict(registration=lock, part=part, size=b, condition=c, results=across, sources=contrasts, trials=trials),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("register", "fit", "dev", "test"))
    ap.add_argument("--sizes", nargs="+", type=int, choices=locate.SIZES, default=locate.SIZES)
    arg = ap.parse_args()
    if arg.phase == "register":
        if not (ROOT / "plan.json").exists():
            assert not list(ROOT.rglob("*.json"))
        commit(ROOT / "plan.json", plan())
        print(registered())
    else:
        for size in arg.sizes:
            if arg.phase == "fit":
                fit(size)
            else:
                evaluate(arg.phase, size)
