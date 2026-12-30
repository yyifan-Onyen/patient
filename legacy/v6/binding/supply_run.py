"""Frozen-model diagnostic. Keep the fitting survey disjoint from scoring."""

import argparse
import hashlib
import json
from math import log
from pathlib import Path

import numpy as np

from . import supply as alg
from .assessment import TRIALS, identity
from .curriculum import priors, quality
from .freeze import commit, hashof, load
from .initial_value import collisions
from .sample import OUT, seed
from .task import cases, user

ROOT = OUT / "diagnostics" / "supply"
DESIGN = ROOT / "design.json"
CONDITIONS = ("direct", "recall", "merged")
ARMS = ("equal", "sum", "product", "best", *(f"block{k}" for k in alg.CAPS))
BLOCKS = ("base", "recall")
MODELS = (4, 8)
DRAWS = 20_000
SEED = 268341
FILE_TRIALS = (*TRIALS, *(t + 100 for t in TRIALS))
BUDGETS = (32, 96)
CODE = ("supply", "test_supply", "supply_run", "curriculum", "initial_value", "task", "sample")
CONTRASTS = (
    ("product", "sum"),
    ("product", "equal"),
    ("block1", "equal"),
    ("block1", "product"),
    ("block1", "best"),
    ("block4", "equal"),
    ("block1", "block4"),
)


def source(b, mode, t):
    return OUT / f"train-{b}-{mode}-{t}.jsonl"


def design():
    return dict(
        files={p.name: identity(p) for b in MODELS for m in BLOCKS for t in FILE_TRIALS if (p := source(b, m, t))},
        code={k: identity(Path(__file__).parent / f"{k}.py") for k in CODE},
        task=hashof(cases("train")),
        size=MODELS,
        inputs=CONDITIONS,
        survey=TRIALS,
        diagnostic_seeds=FILE_TRIALS[3:],
        excluded=collisions(),
        history="Retrospective after observing training runs and support statistics. No weight updates.",
        goal="A fresh bank yielding one positive or both binary grades at every prompt within each episode.",
        design="One random permutation of a separate finite bank per prompt, no replacement. "
        "In merged recall, form one bank and one demand per distinct history. "
        "Do not reuse an observation from the survey. Dropped every overlapping offline seed. "
        "Fixed allocations use the mean over three separate eight-per-cell surveys.",
        objectives=alg.EVENTS,
        policies=ARMS,
        grid=alg.GRID,
        primary=alg.PRIMARY,
        block=alg.CAPS,
        inference="Training sources are the units. Simultaneous bootstrap across the seven within-format "
        "differences at 32 and cross-format differences in sequential completion. Other budgets descriptive. "
        "Separate Chernoff intervals for the mean sequential completion probability at 32 and 96 "
        "assuming independent pools across episodes. Conditional on the training design and frozen model.",
        comparisons=CONTRASTS,
        bootstrap=DRAWS,
        seed=SEED,
        absolute=BUDGETS,
    )


def verify():
    stamp = hashof(design())
    assert stamp == hashof(load(DESIGN))
    return stamp


def register():
    assert not (ROOT / "complete.json").exists()
    commit(DESIGN, design())
    print("Locked scope", verify())


def grade(b, rows, mode):
    blocked = {int(k) for k in collisions()}
    seeds = set()
    dropped = 0
    pools = np.zeros((len(rows), 2), dtype=int)
    survey = np.zeros((len(TRIALS), len(rows), 2), dtype=int)
    for t in FILE_TRIALS:
        raw = source(b, mode, t)
        offline = t >= 100
        data = pools if offline else survey[TRIALS.index(t)]
        with raw.open() as f:
            for i, row in enumerate(rows):
                digest = hashlib.sha256(user(row, mode).encode()).hexdigest()
                for k in range(32 if offline else 8):
                    x = json.loads(next(f))
                    key = seed("samples", "train", t, i, k)
                    assert (x["idx"], x["k"], x["seed"], x["prompt_hash"]) == (i, k, key, digest)
                    if offline and key in blocked:
                        dropped += 1
                        continue
                    assert key not in seeds
                    seeds.add(key)
                    passed = int(x["finish"] == "stop" and quality(row, x["text"], mode))
                    assert passed in (0, 1)
                    data[i] += (passed, 1)
            assert not f.read()
        if not offline:
            q = priors(rows, b, t, mode)
            np.testing.assert_allclose((data[:, 0] + 1) / 10, q, atol=1.0e-12, rtol=0)
    assert dropped == sum(t >= 100 for a in collisions().values() for _, t, _, _ in a)
    assert len(seeds) == len(rows) * 120 - dropped and (survey[:, :, 1] == 8).all()
    assert pools[:, 1].sum() == 96 * len(rows) - dropped
    return dict(size=b, mode=mode, pool=pools.tolist(), survey=survey.tolist(), drop=dropped)


def generate(b):
    stamp = verify()
    rows = cases("train")
    assert len(rows) == 1024 and len(set(x["source"] for x in rows)) == 256
    for t in range(0, len(rows), 4):
        cells = rows[t : t + 4]
        assert len(set(x["source"] for x in cells)) == 1
        assert [x["cell"] for x in cells] == list(range(4))
        assert len(set(user(x) for x in cells)) == 4
        assert len(set(user(x, "recall") for x in cells)) == 2
        for a, d in ((0, 1), (2, 3)):
            assert user(cells[a], "recall") == user(cells[d], "recall")
            assert cells[a]["target"] == cells[d]["target"]
    for mode in BLOCKS:
        dataset = grade(b, rows, mode)
        commit(ROOT / f"inputs-{b}-{mode}.json", dict(design=stamp, data=dataset))
        print(b, mode, "excluded", dataset["drop"], "bank", hashof(dataset)[:16], flush=True)


def score(b, condition, event, data):
    end = len(data["pool"])
    assert end == 1024 and data["size"] == b
    assert data["mode"] == ("base" if condition == "direct" else "recall")
    raw = np.array(data["pool"])
    prior = np.array(data["survey"])
    entries = {a: [] for a in ARMS}
    attainable = []
    for i in range(0, end, 4):
        k = 2 if condition == "merged" else 4
        support = raw[i : i + 4].reshape(k, -1, 2).sum(1)
        survey = prior[:, i : i + 4].reshape(len(TRIALS), k, -1, 2).sum(2)
        possible = bool((support[:, 0] > 0).all() and (event == "hit" or (support[:, 1] > support[:, 0]).all()))
        attainable.append(int(possible))
        info = alg.bank(support.tolist(), survey.tolist(), event)
        assert set(entries) == set(info)
        for name, v in info.items():
            assert v.min() >= -1.0e-12 and v.max() <= int(possible) + 1.0e-10
            assert np.diff(v).min() > -1.0e-11
            entries[name].append(v.tolist())
    print(b, condition, event, "scored", hashof(entries)[:12], flush=True)
    return dict(eligible=attainable, curves=entries, n=256, bank=hashof(data))


def estimate(b):
    stamp = verify()
    for condition in CONDITIONS:
        mode = "base" if condition == "direct" else "recall"
        record = load(ROOT / f"inputs-{b}-{mode}.json")
        assert record["design"] == stamp
        for event in alg.EVENTS:
            data = score(b, condition, event, record["data"])
            commit(ROOT / f"series-{b}-{condition}-{event}.json", dict(design=stamp, data=data))


def divergence(p, q):
    if p == q:
        return 0.0
    if q in (0.0, 1.0):
        return float("inf")
    return (p * log(p / q) if p else 0.0) + ((1 - p) * log((1 - p) / (1 - q)) if p < 1.0 else 0.0)


def limits(p, n, alpha):
    target = log(1 / alpha) / n

    def edge(outside):
        inside = p
        for _ in range(65):
            v = (inside + outside) / 2
            if divergence(p, v) <= target:
                inside = v
            else:
                outside = v
        return float(outside)

    return [edge(0.0), edge(1.0)]


def bootstrap(contrasts):
    x = np.column_stack(list(contrasts.values()))
    n, k = x.shape
    assert n == 256 and k == len(MODELS) * len(alg.EVENTS) * (len(CONDITIONS) * len(CONTRASTS) + 2)
    active = np.ptp(x, axis=0) > 1.0e-13
    mean = x.mean(0)
    rng = np.random.default_rng(SEED)
    values = np.vstack([rng.multinomial(n, np.full(n, 1.0 / n), size=500) @ x / n for _ in range(DRAWS // 500)])
    sd = values.std(0, ddof=1)
    q = np.max(abs((values[:, active] - mean[active]) / sd[active]), axis=1)
    cut = float(np.quantile(q, 0.95, method="higher"))
    bounds = {
        row: dict(point=float(m), interval=[float(m - cut * d), float(m + cut * d)] if ok else None)
        for row, m, d, ok in zip(contrasts, mean, sd, active, strict=True)
    }
    return dict(n=n, requested=k, active=int(active.sum()), cut=cut, values=bounds)


def report():
    stamp = verify()
    level = 0.05 / (2 * len(alg.EVENTS) * len(CONDITIONS) * len(MODELS) * len(BUDGETS))
    details = {}
    contrasts = {}
    for b in MODELS:
        for event in alg.EVENTS:
            main = {}
            for condition in CONDITIONS:
                record = load(ROOT / f"series-{b}-{condition}-{event}.json")
                assert record["design"] == stamp
                data = record["data"]
                assert data["bank"] == hashof(
                    load(ROOT / f"inputs-{b}-{'base' if condition == 'direct' else 'recall'}.json")["data"]
                )
                arrays = {name: np.asarray(x) for name, x in data["curves"].items()}
                means = {name: x.mean(0).tolist() for name, x in arrays.items()}
                asserts = [limits(means["block1"][alg.GRID.index(k)], 256, level) for k in BUDGETS]
                key = f"{b}/{event}/{condition}"
                details[key] = dict(
                    budgets=alg.GRID,
                    average=means,
                    attainable=sum(data["eligible"]),
                    limits=asserts,
                    hash=hashof(record),
                )
                j = alg.GRID.index(alg.PRIMARY)
                for i, h in CONTRASTS:
                    contrasts[f"{key}/{i}-{h}"] = arrays[i][:, j] - arrays[h][:, j]
                main[condition] = arrays["block1"][:, j]
                print(key, details[key]["attainable"], *[round(100 * means[a][j], 2) for a in ARMS], flush=True)
            for f, g in (("recall", "direct"), ("merged", "recall")):
                contrasts[f"{b}/{event}/block1/{f}-{g}"] = main[f] - main[g]
    results = dict(design=stamp, alpha=level, table=details, tests=bootstrap(contrasts))
    commit(ROOT / "complete.json", results)
    print("final", hashof(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["register", "verify", "generate", "estimate", "report"])
    parser.add_argument("--size", type=int, choices=MODELS)
    args = parser.parse_args()
    if args.action in ("generate", "estimate"):
        assert args.size in MODELS
        (generate if args.action == "generate" else estimate)(args.size)
    elif args.action == "register":
        register()
    elif args.action == "report":
        report()
    else:
        print(verify())
