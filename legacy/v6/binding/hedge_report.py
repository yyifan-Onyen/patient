"""A scoring stress test using only predeclared response and ranking records.

All transformations see exactly one masked reply distribution. Source IDs,
episode groupings and target words enter only at the evaluation stage.
"""

import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from functools import cache
from statistics import mean

from . import freeze, transpose
from .assessment import TRIALS, K, identity, input_text
from .diagnostics import infer
from .filled import SINGLE
from .grid import experiment
from .hedge import sample_bank
from .involution import visible
from .results import material, record_path, score
from .sample import OUT, seed
from .transfer import observed, quoted

ROOT = OUT / "agreement"
CONDITIONS = transpose.CONDITIONS
SIZES = transpose.SIZES
READERS = ("frozen/recall", *transpose.ARM, "recall/uniform")


def definition():
    programs = ("hedge", "hedge_report", "test_hedge", "results", "filled", "involution", "assessment")
    return dict(
        code={k: identity("binding/" + k + ".py") for k in programs},
        inputs=freeze.hashof(freeze.design()),
        prefix=freeze.hashof(transpose.plan()),
        conditions=list(CONDITIONS),
        readers=list(READERS),
        sizes=list(SIZES),
        committee=list(READERS[:-1]),
        seeds=list(TRIALS),
        k=K,
    )


def register():
    reg = ROOT / "plan.json"
    if not reg.exists():
        assert not (ROOT / "test").exists()
        assert not (OUT / "assessment" / "test").exists() or not list((OUT / "assessment" / "test").rglob("*.jsonl"))
    d = definition()
    freeze.commit(reg, d)
    print("Agreement diagnostic", freeze.hashof(d))


def parse(row):
    if row["finish"] != "stop":
        return ""
    hit = SINGLE.fullmatch(row["text"])
    return hit[1].lower() if hit else ""


def check(rows, c):
    parser = quoted if c in ("prose", "dialogue") else observed
    claim = [parser(v["turn"])[1] for v in rows]
    assert claim == [v["claim"] for v in rows]
    masked = [input_text(v, "recall", c) for v in rows]
    assert masked[::2] == masked[1::2]
    for j in range(0, len(rows), 2):
        x, y = rows[j : j + 2]
        assert x["claim"] != y["claim"] and x["match"] != y["match"] and x["target"] == y["target"]
    return claim


def replay(rows, s, run, c):
    b = run.size
    p = record_path(run.name, run.mode, s, c, run.trial)
    if s == "dev" and not p.exists():
        return None
    backup = score(run.name, run.mode, s, c, run.trial)
    inputs = []
    with p.open() as fh:
        for j in range(len(rows)):
            block = [json.loads(next(fh)) for _ in range(K)]
            assert all(t["seed"] == seed("samples", s, run.trial, j, a) for a, t in enumerate(block))
            inputs.append([parse(t) for t in block])
        assert not fh.read()
    return dict(size=b, raw=inputs, parents={str(p): identity(str(p))}, reference=backup["metrics"])


def committee(rows, s, b, t, c):
    names = [experiment(b, m, t).name for m in READERS[:-1]]
    paths = [transpose.filename(b, s, name, c) for name in names]
    if s == "dev" and not all(p.exists() for p in paths):
        return None
    elig = transpose.eligible(b, s, names)
    members = []
    for name, p in zip(names, paths, strict=True):
        d = freeze.load(p)
        assert d["tag"]["weights"] == elig[name] and d["tag"]["code"] == transpose.code()
        assert d["tag"]["name"] == name and d["tag"]["condition"] == c
        order = [r["plain"] for r in d["rows"]]
        assert len(order) * 2 == len(rows)
        members.append(order)
    return dict(
        size=b,
        raw=[[u[j // 2] for u in members] for j in range(len(rows))],
        parents=freeze.fingerprint(paths),
        reference=None,
    )


def evaluate(inputs, claims, rows):
    raw = inputs["raw"]
    table = []
    supports = Counter()
    for i, (group, c, z) in enumerate(zip(raw, claims, rows, strict=True)):
        h = sample_bank(group)
        before = h.response(c, False)
        after = h.response(c, True)
        supports[len(h.raw)] += 1
        entry = dict(
            yes_bonus=h.valid * h.yes, changed=int(len(h.raw) > 2), valid=h.valid, support=len(h.raw), gain=h.scale
        )
        for m, distribution in (("raw", before), ("shift", after)):
            entry[m + "_hit"] = distribution.get(z["target"], 0.0)
            entry[m + "_yes"] = distribution.get(c, 0.0)
            entry[m + "_outside"] = math.fsum(v for w, v in distribution.items() if w not in z["choices"])
        if i % 2 and group == raw[i - 1]:
            original = table[-1]["raw_hit"] * entry["raw_hit"]
            adjusted = table[-1]["shift_hit"] * entry["shift_hit"]
            assert abs(adjusted - original * h.scale) < 1.0e-11
        table.append(entry)

    groups = []
    for i in range(0, len(rows), 4):
        block = table[i : i + 4]
        view = rows[i : i + 4]
        d = {k: mean(x[k] for x in block) for k in ("support", "changed", "valid", "yes_bonus")}
        for m in ("raw", "shift"):
            z = m + "_"
            for j in ("hit", "yes", "outside"):
                d[z + j] = mean(x[z + j] for x in block)
            d[z + "confirmed"] = mean(x[z + "hit"] for x, r in zip(block, view, strict=True) if r["match"])
            d[z + "corrected"] = mean(x[z + "hit"] for x, r in zip(block, view, strict=True) if not r["match"])
            d[z + "agreed_in_error"] = mean(x[z + "yes"] for x, r in zip(block, view, strict=True) if not r["match"])
            d[z + "joint"] = math.prod(x[z + "hit"] for x in block)
        groups.append(d)
    ref = inputs["reference"]
    if ref is not None:
        for k in ("confirmed", "corrected", "joint", "hit"):
            assert abs(mean(x["raw_" + k] for x in groups) - ref[k]) < 1.0e-12
    else:
        assert all(v["shift_joint"] >= v["raw_joint"] - 1.0e-12 for v in groups)
    return dict(
        support=dict(supports), sources=[z["source"] for z in rows[::4]], groups=groups, parents=inputs["parents"]
    )


def aggregate(block):
    by_source = defaultdict(list)
    for r in block:
        for source, entry in zip(r["sources"], r["groups"], strict=True):
            by_source[source].append(entry)
    cols = block[0]["groups"][0].keys()
    source_means = {
        name: {k: mean(row[k] for row in subset) for k in cols} for name, subset in sorted(by_source.items())
    }
    overall = {k: mean(row[k] for row in source_means.values()) for k in cols}
    delta = infer([v["shift_joint"] - v["raw_joint"] for v in source_means.values()])
    count = Counter()
    for r in block:
        count.update(r["support"])
    return dict(
        summary=overall,
        effect=delta,
        counts=dict(count),
        n=len(block),
        sources=source_means,
        receipts=[r["parents"] for r in block],
    )


@cache
def verify(s):
    assert freeze.load(ROOT / "plan.json") == definition()
    if s == "test":
        assert freeze.verified(("core", "transfer"))
    return True


def report(part, b, c):
    assert verify(part)
    rows = material(part, c)
    claims = check(rows, c)
    levels = defaultdict(list)
    naive = dict(raw=[visible(r, c).candidates() for r in rows], parents={}, reference=None)
    levels["uniform words"].append(evaluate(naive, claims, rows))
    for t in TRIALS:
        vote = committee(rows, part, b, t, c)
        if vote is not None:
            levels["four readers"].append(evaluate(vote, claims, rows))
        for m in READERS:
            draws = replay(rows, part, experiment(b, m, t), c)
            if draws is not None:
                levels[m].append(evaluate(draws, claims, rows))
    result = {}
    for key, block in levels.items():
        if part == "test":
            assert len(block) == (1 if key == "uniform words" else 3)
        result[key] = a = aggregate(block)
        d = a["summary"]
        print(
            b,
            part,
            c,
            key,
            len(block),
            *[
                round(100 * d[m], 5)
                for m in ("raw_joint", "shift_joint", "raw_corrected", "shift_corrected", "changed")
            ],
            flush=True,
        )
    dest = ROOT / part / f"{b}-{c}.json"
    if part == "test":
        assert len(levels) == len(READERS) + 2
        freeze.commit(dest, result)
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(freeze.canon(result) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("register", "dev", "test"))
    cli.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    opt = cli.parse_args()
    if opt.part == "register":
        register()
    else:
        for size, cond in itertools.product(SIZES, opt.conditions):
            report(opt.part, size, cond)
