"""Re-read corresponding draw indices without assuming methods sample independently."""

import argparse
import json
from functools import lru_cache
from itertools import product
from math import isclose, prod

from . import analysis, sensitivity
from .assessment import TRIALS, K, identity
from .draw_covariance import combine, moments
from .freeze import commit, design, hashof, load
from .grid import experiment
from .results import material, record_path, turn_score
from .sample import OUT, seed

ROOT = OUT / "paired-draws"
PAIRS = (*sensitivity.METHODS, ("base/paired", "base/vanilla"), ("recall/paired", "recall/vanilla"))
SIZES = (4, 8)


def definition():
    return dict(
        plan=hashof(design()),
        pairs=list(map(list, PAIRS)),
        k=K,
        trials=list(TRIALS),
        sizes=list(SIZES),
        condition="main",
        words="Supplementary diagnostic, conditional decoding variance.",
        code={
            name: identity("binding/" + name + ".py")
            for name in (
                "draw_pairs",
                "draw_covariance",
                "test_draw_covariance",
                "analysis",
                "sensitivity",
                "assessment",
                "grid",
                "results",
                "sample",
            )
        },
    )


@lru_cache(None)
def seed_rows(split):
    n = len(material(split, "main"))
    keys = {(t, i, k): seed("samples", split, t, i, k) for t, i, k in product(TRIALS, range(n), range(K))}
    assert len(set(keys.values())) == len(keys) == n * K * 3
    return keys


@lru_cache(None)
def bits(split, b, method, t):
    key = seed_rows(split)
    run = experiment(b, method, t)
    rows = material(split, "main")
    path = record_path(*run.args(split, "main"))
    primary = analysis.cached(run, split, "main")
    assert primary is not None and len(primary["groups"]) == len(rows) // 4
    cell = []
    with path.open() as f:
        for i, r in enumerate(rows):
            flags = 0
            for k in range(K):
                o = json.loads(next(f))
                assert (o["idx"], o["k"], o["seed"]) == (i, k, key[t, i, k])
                hit = turn_score(o["text"], o["finish"], r, run.mode)[0]["hit"]
                assert hit in (0, 1)
                flags += int(hit) << k
            cell.append(flags)
            assert flags.bit_count() == K * primary["groups"][i // 4]["rates"][i % 4]
        assert next(f, None) is None
    return cell, primary, identity(str(path))


def evaluate(b, split, pair):
    chunks = []
    archived = [[], []]
    stamps = {}
    seeds = []
    diffs = []
    for t in TRIALS:
        (a, ua, sa), (bts, ub, sb) = [bits(split, b, m, t) for m in pair]
        assert len(a) == len(bts)
        archived[0].append(ua)
        archived[1].append(ub)
        stamps[str(t)] = [sa, sb]
        one = []
        change = 0
        for i in range(0, len(a), 4):
            ax = a[i : i + 4]
            ay = bts[i : i + 4]
            x = [v.bit_count() for v in ax]
            y = [v.bit_count() for v in ay]
            c = [(v & w).bit_count() for v, w in zip(ax, ay, strict=True)]
            z = moments(K, x, y, c)
            one.append(z)
            change += prod(x) - prod(y)
        diff = change / (K**4 * len(one))
        assert isclose(diff, ua["metrics"]["joint"] - ub["metrics"]["joint"], abs_tol=1e-12)
        diffs.append(diff)
        seeds.append(combine(one))
        chunks.extend(one)
    agg = combine(chunks)
    assert abs(agg["sum_se"] - sum(map(sensitivity.monte_carlo, archived))) < 1e-12
    return dict(
        policies=list(pair), records=stamps, per_seed=seeds, diffs=diffs, delta=sum(diffs) / len(diffs), overall=agg
    )


def run(split, sizes):
    path = ROOT / "design.json"
    if split == "register":
        commit(path, definition())
        print(hashof(definition()), flush=True)
        return
    if split == "test":
        assert tuple(sizes) == SIZES
    analysis.verify_holdout(split)
    assert load(path) == definition()
    for b in sizes:
        result = {}
        for pair in PAIRS:
            tag = " vs ".join(pair)
            info = evaluate(b, split, pair)
            z = info["overall"]
            print(
                split,
                b,
                tag,
                *[
                    round(100 * t, 4)
                    for t in (info["delta"], z["mc_se"], z["independent_se"], *z["marginal_se_range"], z["sum_se"])
                ],
                flush=True,
            )
            result[tag] = info
        commit(
            ROOT / split / f"{b}.json",
            dict(results=result, signature=hashof(definition()), n_seeds=len(seed_rows(split))),
        )
        bits.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("register", "dev", "test"))
    p.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    opt = p.parse_args()
    run(opt.phase, opt.sizes)
