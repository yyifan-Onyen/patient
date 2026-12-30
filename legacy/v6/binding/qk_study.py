"""Lock the exploratory query-key comparison after development, before
extracting any held-out key scores. The existing benchmark has already
been observed in other studies. No confirmation on an untouched corpus
is implied. This follow-up retains every view and every seed.
"""

import argparse
import itertools
from dataclasses import asdict, replace
from functools import lru_cache

import numpy as np

from . import qk_attention as scale
from . import qk_loss as fit
from . import qk_pilot as pilot
from . import qk_read as reader
from .assessment import TRIALS, identity
from .freeze import commit, hashof, load
from .sample import seed

ROOT = reader.ROOT / "study"
ORDER = reader.CONDITIONS
SIZES = reader.SIZES
BACKEND = "cuda"
MAIN = "plain"
CONTROLS = ("initial", "individual-initial", "scrambled", "permuted-label", "noise")
BASE_TRIAL = 27
PASSES = 20000
SEED = 450711


@lru_cache(None)
def selection():
    """Report all 36 candidate maps. Only individual, first-seed development scores count."""
    table = {}
    refs = {}
    for form, trans, reg in itertools.product(scale.CANDIDATES, scale.TRANSFORMS, scale.RATES):
        values = []
        tag = f"{form}-{trans}-{reg}"
        refs[tag] = []
        for b, c in itertools.product(SIZES, ORDER):
            folder = scale.HOME / BACKEND / str(b) / c
            file = folder / (tag + ".json")
            rec = load(file)
            key = rec["tag"]
            assert key["program"] == identity(scale.__file__) and key["spec"] == pilot.spec()
            assert key["size"] == b and key["trial"] == BASE_TRIAL and key["backend"] == BACKEND
            assert (key["form"], key["transform"], key["reg"], key["split"]) == (form, trans, str(reg), "dev")
            values.append(float(np.mean(rec["out"]["joint"])))
            refs[tag].append(identity(str(file)))
            if trans == "raw" and reg == fit.REG:
                src = pilot.PILOT / BACKEND / str(b) / "dev" / c / f"{form}-{BASE_TRIAL}.json"
                assert load(src)["out"]["27/individual"] == rec["out"]
        table[tag] = dict(by_cell=values, macro=float(np.mean(values)))
    win = max(table, key=lambda k: table[k]["macro"])
    assert len(table) == 36 and win == f"{MAIN}-raw-{fit.REG}", win
    return dict(winner=win, grid=table, refs=refs)


@lru_cache(None)
def protocol():
    tags = {}
    for b, t, f in itertools.product(SIZES, TRIALS, fit.VIEWS):
        meta, params = pilot.address(pilot.PILOT, BACKEND, b, t, f)
        spec = load(meta)
        assert spec["tag"]["spec"] == pilot.spec()
        assert spec["params"] == identity(str(params))
        tags[f"{b}-{t}-{f}"] = [identity(str(meta)), spec["params"]]
    return dict(
        train=pilot.spec(),
        inputs=tags,
        analysis=identity(__file__),
        tuning=selection(),
        reference=MAIN,
        backend=BACKEND,
        paired=[["linked", "shuffle"], ["linked", "individual"]],
        family="two sizes by four conditions by both contrasts, on the development-selected raw features",
        inference="per-profile simultaneous standardized bootstrap intervals with fixed survey runs. "
        "All other maps, heads, nulls and precision checks descriptive.",
        controls=list(CONTROLS),
        trials=list(TRIALS),
        collection="use only words and source-free features of one account at prediction",
        reps=PASSES,
        seed=SEED,
    )


@lru_cache(None)
def check(write=False):
    obj = protocol()
    out = ROOT / "protocol.json"
    if write and not out.exists():
        assert not (ROOT / "test").exists()
        for b, c in itertools.product(SIZES, ORDER):
            assert not any(f.exists() for f in reader.paths(b, BACKEND, "test", c))
        commit(out, obj)
    assert load(out) == obj
    return hashof(obj)


def relabel(ev, lens, trial):
    """Random new target index, fixed among fits. Keep all supervision locations."""
    rng = np.random.default_rng(seed("probe-negative", trial))
    labels = rng.integers(0, lens[ev.ids])
    assert len(labels) == len(ev.ids)
    return replace(ev, targets=labels)


def scatter(x, lens):
    """Negative control. Replace features by iid noise independently at each training and evaluation input."""
    start = seed("noise-features", x)
    return np.random.default_rng(start).standard_normal((sum(lens), 3456), dtype=np.float32)


def reorder(docs, lens, trial):
    """Deterministic shuffle of the word mapping for one account at a time."""
    maps = []
    start = 0
    for d, n in zip(docs, lens, strict=True):
        key = seed("key-scramble", trial, hashof(asdict(d)))
        maps.extend(start + np.random.default_rng(key).permutation(n))
        start += n
    return np.asarray(maps)


def negatives(b):
    stamp = check()
    docs = reader.documents("train", "main")
    raw, info = reader.inspect(b, BACKEND, "train", "main", docs)
    lens = np.array(info["lengths"])
    x = fit.view(raw, MAIN)
    for t in TRIALS:
        out = ROOT / "null" / f"{b}-{t}.json"
        if out.exists():
            assert load(out)["plan"] == stamp
            continue
        ev = fit.certified(b, t, docs)
        groups = {k: fit.grouping(ev, lens, k, t) for k in fit.METHODS}
        design = fit.design(x, lens, ev)
        u, owners, z = design
        rng = np.random.default_rng(seed("probe-hessian", t))
        direction = rng.standard_normal(u.shape[1])
        assert direction.size == 3456
        w = {}
        curv = {}
        for k, g in groups.items():
            group = g[owners]
            n = int(group.max() + 1)
            _obj, grad = fit.loss(np.zeros(u.shape[1]), u, group, n, 0.0)
            denom = np.bincount(group)[group] + 1
            analytic = u.T @ (1.0 / denom)
            np.testing.assert_allclose(analytic, grad, atol=1.0e-10, rtol=1.0e-10)
            w[k] = -grad / z
            delta = u @ direction
            curvature = np.sum((delta**2) / denom) - np.sum(np.bincount(group, weights=delta / denom) ** 2)
            assert curvature > 0
            curv[k] = float(curvature)
        np.testing.assert_array_equal(w["linked"], w["shuffle"])
        names = {"initial": w["linked"], "individual-initial": w["individual"]}
        train = {}
        for k, data, y in [
            ("noise", scatter(("train", b, t), lens), ev),
            ("permuted-label", x, relabel(ev, lens, t)),
        ]:
            fitted, stats = pilot.learn(data, lens, y, t, methods=("individual",), single=False)
            names[k] = fitted["individual"]
            train[k] = stats["individual"]
        dest = dict(
            plan=stamp,
            feat=info["sha"],
            id=ev.metadata,
            stats=train,
            curvature=curv,
            weights={k: v.tolist() for k, v in names.items()},
        )
        commit(out, dest)
        print("initial gradient equality", b, t, "curvature", curv, flush=True)


def diagnostic(b, t, docs, lens, standard):
    doc = load(ROOT / "null" / f"{b}-{t}.json")
    assert doc["plan"] == check()
    w = {k: np.asarray(v) for k, v in doc["weights"].items()}
    mid = {k: w[k] for k in ("initial", "individual-initial", "permuted-label")}
    scores = pilot.apply_scores(standard, MAIN, mid)
    scr = reorder(docs, lens, t)
    shuf, _ = pilot.fitted(pilot.PILOT, BACKEND, b, t, MAIN)
    normal = pilot.apply_scores(standard, MAIN, {"individual": shuf["individual"]})["individual"]
    scores["scrambled"] = normal[scr]
    # Source-free noise across positions. No observed feature, index in
    # a group, paired history or response affects these random predictions.
    scores["noise"] = np.concatenate(
        [scatter(("eval", b, t, hashof(asdict(x))), [n]) @ w["noise"] for x, n in zip(docs, lens, strict=True)]
    )
    assert set(scores) == set(CONTROLS)
    return scores


def output(part, b, c):
    return ROOT / part / str(b) / f"{c}.json"


def evaluate(part, b, c):
    stamp = check()
    rows, docs = pilot.inputs(part, c)
    raw, meta = reader.inspect(b, BACKEND, part, c, docs)
    lens = np.array(meta["lengths"])
    results = {}
    for form in fit.VIEWS:
        params = {}
        for t in TRIALS:
            w, _stats = pilot.fitted(pilot.PILOT, BACKEND, b, t, form)
            params.update({(t, k): v for k, v in w.items()})
        scores = pilot.apply_scores(raw, form, params)
        if form == MAIN:
            for t in TRIALS:
                negative = diagnostic(b, t, docs, lens, raw)
                scores.update({(t, k): v for k, v in negative.items()})
        answers = pilot.answers(docs, lens, scores)
        for (t, k), words in answers.items():
            value = pilot.grade(rows, words)
            results[f"{form}/{k}/{t}"] = value
            if part == "dev" and t == BASE_TRIAL and k not in CONTROLS:
                origin = load(pilot.PILOT / BACKEND / str(b) / "dev" / c / f"{form}-27.json")
                assert value == origin["out"][f"27/{k}"]
    info = dict(
        plan=stamp,
        features=meta["sha"],
        rows=hashof(rows),
        sources=[x["source"] for x in rows[::4]],
        part=part,
        size=b,
        condition=c,
        results=results,
    )
    commit(output(part, b, c), info)
    print(
        part,
        b,
        c,
        len(rows) // 4,
        {k: [sum(results[f"{MAIN}/{k}/{t}"]["joint"]) for t in TRIALS] for k in (*fit.METHODS, *CONTROLS)},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("register", "check", "null", "dev", "test"))
    p.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    p.add_argument("--conditions", nargs="+", choices=ORDER, default=ORDER)
    a = p.parse_args()
    print("query-key", check(a.mode == "register"), flush=True)
    if a.mode == "null":
        for b in a.sizes:
            negatives(b)
    if a.mode in ("test", "dev"):
        for b, c in itertools.product(a.sizes, a.conditions):
            evaluate(a.mode, b, c)
