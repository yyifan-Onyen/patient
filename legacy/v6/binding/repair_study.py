"""Common deterministic and randomized fallback after a failed masked answer.

The score ranges are properties of the observed draws. They are not statistical
confidence limits, and all analyses are secondary to strict evaluation.
"""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from math import isclose, prod
from statistics import mean

from . import freeze, transpose
from .assessment import TRIALS, K, identity, input_text
from .filled import SINGLE
from .grid import experiment
from .hedge_report import check
from .repair_range import SCALE, bounds, raw
from .results import material, record_path, turn_score
from .sample import OUT, seed
from .test_repair_range import test_grid, test_polynomial, test_stochastic

ROOT = OUT / "repair-range"
ARMS = ("paired", "shuffle", "vanilla", "uniform")
COMPARISONS = (("paired", "shuffle"), ("paired", "vanilla"), ("vanilla", "uniform"))
CASES = transpose.CONDITIONS
FALLBACKS = ("strict", "plain", "transposed")
PROGRAMS = (
    "repair_range repair_study test_repair_range filled transpose involution results assessment grid "
    "hedge_report task transfer"
).split()


def unique_inputs(rows, condition):
    check(rows, condition)
    texts = [input_text(r, "recall", condition) for r in rows]
    assert texts[::2] == texts[1::2]
    assert len(set(texts)) == len(rows) // 2
    assert len(rows) % 4 == 0
    for j in range(0, len(rows), 4):
        assert len({r["group"] for r in rows[j : j + 4]}) == 1
        assert len({r["source"] for r in rows[j : j + 4]}) == 1
    return freeze.hashof(texts)


def plan():
    test_stochastic()
    test_grid()
    test_polynomial()
    return dict(
        code={k: identity(f"binding/{k}.py") for k in PROGRAMS},
        parent=freeze.hashof(freeze.design()),
        fallback=freeze.hashof(transpose.plan()),
        texts={f"{s}-{c}": unique_inputs(material(s, c), c) for s, c in product(("dev", "test"), CASES)},
        scales=SCALE,
        sizes=list(transpose.SIZES),
        modes=list(ARMS),
        consumers=list(FALLBACKS),
        pairs=[list(pair) for pair in COMPARISONS],
        gate="complete both core and transfer blocks at both sizes plus both transpose blocks",
        interpretation="Secondary analysis. The decoder is identical on every dispatch of a masked prompt.",
        stage="4B core and some transfers generated. No combined evaluation. Development format failures known.",
    )


def verify(register=False):
    f = ROOT / "spec.json"
    spec = plan()
    if register and not f.exists():
        assert not (ROOT / "test").exists()
        assert not freeze.complete(8, "core").exists()
        freeze.commit(f, spec)
    assert freeze.load(f) == spec
    print("Common fallback", freeze.hashof(spec), flush=True)
    return freeze.hashof(spec)


def fallback(b, s, c, rows):
    label = f"frozen-{b}"
    f = transpose.filename(b, s, label, c)
    z = freeze.load(f)
    tag = z["tag"]
    docs = transpose.inputs(s, c)[1]
    assert tag["inputs"] == freeze.hashof([asdict(x) for x in docs])
    assert tag["weights"] == transpose.eligible(b, s, [label])[label]
    assert tag["code"] == transpose.code() and tag["name"] == label
    assert tag["condition"] == c and tag["split"] == s
    assert len(rows) == 2 * len(z["rows"])
    values = {method: [] for method in FALLBACKS[1:]}
    for x, record in zip(docs, z["rows"], strict=True):
        for name, out in values.items():
            word = record[name]
            assert word in x.candidates() and SINGLE.fullmatch(word)
            out.append(word)
    return values, identity(str(f))


def output(b, arm, t, s, c):
    return record_path(*experiment(b, "recall/" + arm, t).args(s, c))


def vector(total):
    return {
        "joint": prod(total["hit", j] for j in range(4)) / K**4,
        "hit": total["hit"] / (4 * K),
        "outside": total["outside"] / (4 * K),
        "misreject": total["misreject"] / (2 * K),
        "invalid": total["invalid"] / (4 * K),
    }


def one_episode(fh, off, rows, standby, s, t):
    cells = []
    scores = {name: Counter() for name in FALLBACKS}
    for j, r in enumerate(rows[off : off + 4]):
        i = j + off
        alt = {name: turn_score(out[i // 2], "stop", r, "recall")[0] for name, out in standby.items()}
        hits = invalid = 0
        for a in range(K):
            q = json.loads(next(fh))
            assert (q["idx"], q["k"], q["seed"]) == (i, a, seed("samples", s, t, i, a))
            v = turn_score(q["text"], q["finish"], r, "recall")[0]
            abstain = q["finish"] != "stop" or not SINGLE.fullmatch(q["text"])
            assert abstain == bool(v["invalid"]) and not (abstain and v["hit"])
            hits += v["hit"]
            invalid += int(abstain)
            for name in FALLBACKS:
                z = alt[name] if name != "strict" and abstain else v
                scores[name].update(z)
                scores[name]["hit", j] += z["hit"]
        cells.append((hits, invalid))
    values = {name: vector(v) for name, v in scores.items()}
    assert values["strict"]["joint"] == raw(cells, 0, 0, K)
    for name, out in standby.items():
        x, y = (int(out[i // 2] == rows[i]["target"]) for i in (off, off + 2))
        assert values[name]["joint"] == raw(cells, x, y, K)
        assert values[name]["joint"] >= values["strict"]["joint"]
        assert not values[name]["invalid"]
    return {"cells": cells, **values}


def summarize(data, rows):
    values = defaultdict(list)
    for j in range(len(rows) // 4):
        r = rows[j * 4]
        values[r["source"]].append(data[j])
    return {src: {k: mean(x[k] for x in group) for k in data[0]} for src, group in values.items()}


def contrast(left, right, rows):
    stats = []
    for a, b in zip(zip(*left, strict=True), zip(*right, strict=True), strict=True):
        v = bounds([x["cells"] for x in a], [x["cells"] for x in b], K)
        for m in FALLBACKS:
            diff = mean(x[m]["joint"] - y[m]["joint"] for x, y in zip(a, b, strict=True))
            if m == "strict":
                assert isclose(v["strict"], diff, abs_tol=1e-15)
            assert v["fixed_low"] - 1e-15 <= diff <= v["fixed_high"] + 1e-15
            v[m] = diff
        stats.append(v)
    avg = {k: mean(x[k] for x in stats) for k in stats[0]}
    return dict(average=avg, sources=summarize(stats, rows), episodes=len(stats))


def report(b, s, c, spec):
    rows = material(s, c)
    standby, fallback_id = fallback(b, s, c, rows)
    seeds = [t for t in TRIALS if all(output(b, a, t, s, c).exists() for a in ARMS)]
    if s == "test":
        assert seeds == list(TRIALS)
    if not seeds:
        return
    data = defaultdict(list)
    parents = {}
    costs = {}
    for a, t in product(ARMS, seeds):
        f = output(b, a, t, s, c)
        parents[f"{a}-{t}"] = identity(str(f))
        with f.open() as fh:
            block = [one_episode(fh, i, rows, standby, s, t) for i in range(0, len(rows), 4)]
            assert not fh.read()
        data[a].append(block)
        costs[f"{a}-{t}"] = {m: {k: mean(x[m][k] for x in block) for k in block[0][m]} for m in FALLBACKS}
    results = {f"{a}-{z}": contrast(data[a], data[z], rows) for a, z in COMPARISONS}
    record = dict(spec=spec, trials=seeds, inputs=parents, standby=fallback_id, methods=costs, effects=results)
    path = ROOT / s / str(b) / f"{c}-{len(seeds)}.json"
    freeze.commit(path, record)
    main = results["paired-shuffle"]["average"]
    print(
        b,
        s,
        c,
        seeds,
        {
            k: round(100 * main[k], 3)
            for k in ("strict", "fixed_low", "fixed_high", "random_low", "random_high", "plain", "transposed")
        },
        flush=True,
    )


def run(s):
    spec = verify(s == "register")
    if s == "register":
        return
    if s == "test":
        assert freeze.verified(("core", "transfer"))
        for b in transpose.SIZES:
            transpose.finish(b)
    for b, c in product(transpose.SIZES, CASES):
        report(b, s, c, spec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("register", "dev", "test"))
    run(cli.parse_args().phase)
