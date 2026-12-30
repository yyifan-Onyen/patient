"""Matched audits of per-answer edits. Independent of the primary evaluations.

All decisions precede access to the hidden evaluation variables. A sampled
reply that cannot be parsed as the required word is left untouched.
"""

import argparse
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean

from . import protect_turn as policy
from . import realign
from .assessment import TRIALS, K, identity, weights
from .freeze import commit, hashof, load, verified
from .grid import experiment
from .results import material, record_path, turn_score
from .sample import OUT, seed
from .transpose import ARM, CONDITIONS, SIZES

ROOT = OUT / "single-guard"
MODES = ("prefix", "draw")
FIELDS = ("joint", "hit", "confirmed", "corrected", "misreject", "outside", "agreed_in_error", "changed")
FOCUS = ("frozen/recall", *ARM)
WORD = re.compile(r"\W*([a-zA-Z0-9]+)\W*")


def assumption(part, condition):
    rows = material(part, condition)
    results = Counter()
    for i in range(0, len(rows), 4):
        patterns = []
        for r in rows[i : i + 4]:
            freq = policy.counts(r["history"])
            patterns.append(tuple(sorted(freq[w] for w in r["choices"])))
        assert len(set(patterns)) == 1
        m, n = patterns[0]
        results[f"{m}-{n}"] += 1
    return dict(results)


def coverage():
    out = {}
    for part in ("train", "tune", "dev", "test"):
        for c in CONDITIONS if part in ("dev", "test") else CONDITIONS[:2]:
            out[part + "-" + c] = assumption(part, c)
    return out


def spec():
    return dict(
        parent=hashof(realign.definition()),
        extra={n: identity(f"binding/{n}.py") for n in ("protect_turn", "protect_report", "diagnostics", "task")},
        coverage=coverage(),
        sizes=SIZES,
        conditions=CONDITIONS,
        trials=TRIALS,
        modes=MODES,
        alternatives=policy.SYSTEMS,
        protected=policy.GUARDED,
        readers=FOCUS,
        fields=FIELDS,
        checks=policy.exhaustive(),
    )


def study():
    path = ROOT / "study.json"
    if not path.is_file():
        assert not (realign.ROOT / "test").exists() and not (realign.parent.ROOT / "test").exists()
    design = spec()
    commit(path, design)
    return hashof(design)


def sample_inputs(path, split, t, n):
    records = []
    with path.open() as f:
        for i, row in enumerate(map(json.loads, f)):
            j, k = divmod(i, K)
            assert (j, k, seed("samples", split, t, j, k)) == (row["idx"], row["k"], row["seed"])
            records.append((row["text"], row["finish"]))
    assert len(records) == n * K
    return records


def interventions(h, x, base, own, proposed, samples):
    result = []
    for answer, terminal in samples:
        m = WORD.fullmatch(answer) if terminal == "stop" else None
        z = m[1].lower() if m else None
        decisions = policy.edit(h, x, z, base, own, proposed)
        assert tuple(decisions) == policy.SYSTEMS
        result.append(decisions)
    return result


def scores(word, original, row):
    a, f = original if word is None else (word, "stop")
    return turn_score(a, f, row, "recall")[0]


def evaluate(row, x, samples, updates):
    assert x == row["claim"] and len(samples) == len(updates)
    a = policy.counts(row["history"])
    assert all(a[v] == a[x] == 1 for v in row["choices"])
    data = {k: defaultdict(list) for k in policy.SYSTEMS}
    for original, choices in zip(samples, updates, strict=True):
        previous = scores(None, original, row)
        table = {z: scores(z, original, row) for z in set(choices.values())}
        assert previous == table[choices["initial"]]
        assert choices["once"] == choices["guard"]
        for k, w in choices.items():
            current = table[w]
            changed = w != choices["initial"]
            if k in policy.GUARDED:
                if changed:
                    assert not previous["hit"] and previous["outside"]
                assert current["hit"] >= previous["hit"]
                for name in ("outside", "misreject"):
                    assert current.get(name, 0) <= previous.get(name, 0)
                if k == "deny":
                    assert current.get("agreed_in_error", 0) <= previous.get("agreed_in_error", 0)
            for name in FIELDS[1:-1]:
                if name in current:
                    data[k][name].append(current[name])
            data[k]["changed"].append(int(changed))
    return {k: {name: mean(v) for name, v in e.items()} for k, e in data.items()}


def group(cells, deterministic):
    values = {}
    for k in policy.SYSTEMS:
        row = [a[k] for a in cells]
        entry = [math.prod(x["hit"] for x in row)]
        for name in FIELDS[1:]:
            entry.append(mean(z[name] for z in row if name in z))
        values[k] = entry
    if deterministic:
        assert values["deny"][0] == values["agree"][0] == values["initial"][0]
    for k in policy.GUARDED:
        assert values[k][0] >= values["initial"][0]
    return values


def collect(b, part, c, run, mode, path, experiment_id):
    target = ROOT / part / str(b) / mode / run.name / f"{c}-{run.trial}.json"
    aux = realign.path(part, b, run.name, c)
    info = realign.parent.filename(b, part, run.name, c)
    stamp = dict(
        study=experiment_id,
        original=identity(str(info)),
        alternative=identity(str(aux)),
        samples=identity(str(path)) if mode == "draw" else None,
        method=run.method,
        trial=run.trial,
        label=mode,
        condition=c,
        size=b,
        part=part,
    )
    if target.is_file():
        recorded = load(target)
        assert recorded["stamp"] == stamp
        return recorded
    data, extra, index, texts, words = realign.verify(part, b, run.name, c)
    n = len(texts)
    if mode == "draw":
        assert weights(run.name) == load(path.with_suffix(".json"))["weights"]
        raw = sample_inputs(path, part, run.trial, n)
    rows = material(part, c)
    assert len(rows) == n
    values = []
    for i, (h, x, ids) in enumerate(zip(texts, words, index, strict=True)):
        base = data["rows"][i // 2]
        variants = {k: base if j == -1 else extra["rows"][j] for k, j in ids.items()}
        samples = raw[i * K : (i + 1) * K] if mode == "draw" else [(base["plain"], "stop")]
        updates = interventions(h, x, base, variants["own"], variants["statement"], samples)
        values.append(evaluate(rows[i], x, samples, updates))
    result = []
    for i, row in enumerate(rows[::4]):
        result.append(
            dict(source=row["source"], episode=row["group"], scores=group(values[i * 4 : i * 4 + 4], mode == "prefix"))
        )
    out = dict(stamp=stamp, n=n // 4, rows=result)
    commit(target, out)
    return out


def read(results):
    groups = defaultdict(list)
    for result in results:
        for z in result["rows"]:
            groups[z["source"], z["episode"]].append(z["scores"])
    summary = {}
    for k in policy.SYSTEMS:
        summary[k] = {
            name: mean(mean(item[k][j] for item in v) for v in groups.values()) for j, name in enumerate(FIELDS)
        }
    sources = sorted({s for s, _ in groups})
    deltas = defaultdict(list)
    for (s, _g), v in groups.items():
        assert len(v) == len(results)
        deltas[s].append(mean(t["guard"][0] - t["initial"][0] for t in v))
    import numpy as np

    contributions = np.array([sum(deltas[s]) for s in sources])
    ns = np.array([len(deltas[s]) for s in sources])
    rng = np.random.default_rng(7567)
    effects = []
    for _ in range(20):
        z = rng.integers(0, len(sources), (500, len(sources)))
        effects.extend(contributions[z].sum(1) / ns[z].sum(1))
    gain = summary["guard"]["joint"] - summary["initial"]["joint"]
    assert abs(gain - contributions.sum() / ns.sum()) < 1e-10
    lo, hi = np.quantile(effects, [0.025, 0.975])
    return dict(
        n=len(groups),
        sources=len(sources),
        seeds=len(results),
        metrics=summary,
        gain=dict(mean=gain, lo=float(lo), hi=float(hi)),
    )


def execute(part, subset=False):
    mark = study()
    if part == "test":
        assert not subset
        verified(blocks=("core", "transfer"))
    summaries = {}
    for b, mode, c, key in itertools.product(SIZES, MODES, CONDITIONS, FOCUS):
        cells = []
        trials = TRIALS[:1] if key == FOCUS[0] and mode == "prefix" else TRIALS
        for t in trials:
            run = experiment(b, key, t)
            f = record_path(*run.args(part, c))
            if subset and (not realign.path(part, b, run.name, c).is_file() or (mode == "draw" and not f.is_file())):
                continue
            cells.append(collect(b, part, c, run, mode, f, mark))
        if not cells:
            continue
        out = read(cells)
        summaries[f"{b}-{mode}-{c}-{key}"] = out
        m = out["metrics"]
        print(b, mode, c, key, len(cells), *(f"{100 * m[s]['joint']:.2f}" for s in policy.SYSTEMS), flush=True)
    report = dict(study=mark, summaries=summaries)
    commit(ROOT / part / f"summary-{hashof(report)[:16]}.json", report)
    print("Summary", hashof(report), len(summaries))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("register", "dev", "test"))
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    if a.part == "register":
        print("Guard", study(), coverage(), policy.exhaustive())
    else:
        execute(a.part, a.partial)
