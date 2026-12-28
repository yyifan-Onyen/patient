"""Sensitivity of the lexical intervention to the reliability of the second guess."""

import argparse
import itertools
from collections import Counter, defaultdict
from statistics import mean

from .analysis import write
from .assessment import TRIALS, identity
from .diagnostics import infer
from .freeze import commit, hashof, load
from .grid import experiment
from .transpose import ARM, CONDITIONS, ROOT, SIZES, filename, finish, inputs, plan

PAIRED = ("ordinary", "mirror", "checked", "two", "two_mirror")


def compare(current, prior):
    """No proposed word, no reference pair and no retrieval from other accounts."""
    same = set(current["words"]) == set(prior["words"])
    raw = current["plain"]
    m = current["transposed"]
    if not same:
        return dict(ordinary=raw, mirror=m, checked=raw, two=raw, two_mirror=raw, same=False)
    x, y = current["words"]
    assert prior["words"] == current["words"]
    observed = sum(r["observed"][x] - r["observed"][y] for r in (current, prior))
    changed = sum(r["intervention"][x] - r["intervention"][y] for r in (current, prior))
    return dict(
        ordinary=raw,
        mirror=m,
        checked=m,
        two=x if observed >= 0 else y,
        two_mirror=x if observed >= changed else y,
        same=True,
    )


def run_one(b, part, arm, c, t):
    name = experiment(b, arm, t).name
    docs, _ = inputs(part, c)
    rows = docs[::2]
    raw = load(filename(b, part, name, c))
    ref = load(filename(b, part, f"frozen-{b}", c))
    assert raw["tag"]["inputs"] == ref["tag"]["inputs"]
    pair = [compare(x, y) for x, y in zip(raw["rows"], ref["rows"], strict=True)]
    assert len(pair) == len(rows)
    samples = []
    for j in range(0, len(rows), 2):
        r = rows[j]
        old = pair[j : j + 2]
        v = dict(source=r["source"], episode=r["group"], agreement=mean(x["same"] for x in old))
        for policy in PAIRED:
            right = [int(o[policy] == x["target"]) for o, x in zip(old, rows[j : j + 2], strict=True)]
            v[policy + "_hit"] = mean(right)
            v[policy + "_joint"] = int(all(right))
            v[policy + "_outside"] = mean(int(o[policy] not in r["choices"]) for o in old)
        samples.append(v)
    return samples


def summary(data):
    d = [v for sample in data for v in sample]
    means = {k: mean(v[k] for v in d) for k in d[0] if k not in ("source", "episode")}
    diffs = {}
    for x, y in (("checked", "ordinary"), ("two_mirror", "two"), ("checked", "mirror")):
        scores = defaultdict(list)
        counts = Counter()
        for v in d:
            delta = v[x + "_joint"] - v[y + "_joint"]
            scores[v["source"]].append(delta)
            counts[delta] += 1
        t = infer([mean(s) for _, s in sorted(scores.items())])
        t.update(
            gains=counts[1],
            losses=counts[-1],
            seeds=[mean(v[x + "_joint"] - v[y + "_joint"] for v in run) for run in data],
        )
        diffs[x + "-" + y] = t
    return dict(avg=means, comparisons=diffs, count=len(d))


def lock():
    stamp = {f: identity("binding/" + f + ".py") for f in ("coherence", "align", "transpose_report")}
    doc = dict(analyses=stamp, parent=hashof(plan()), policies=list(PAIRED))
    path = ROOT / "reading.json"
    if not path.exists():
        assert not any((ROOT / "test").rglob("*.json"))
    commit(path, doc)
    return hashof(doc)


def report(part, partial=False):
    design = lock()
    if part == "test":
        assert not partial
        for b in SIZES:
            finish(b)
    results = {}
    ts = [27] if partial else TRIALS
    for b, arm, c in itertools.product(SIZES, ARM, CONDITIONS):
        if partial and not filename(b, part, experiment(b, arm, 27).name, c).exists():
            continue
        z = summary([run_one(b, part, arm, c, t) for t in ts])
        results.setdefault(b, {}).setdefault(arm, {})[c] = z
        print(
            b,
            arm,
            c,
            *(round(z["avg"][k + "_joint"] * 100, 1) for k in PAIRED),
            round(z["avg"]["agreement"] * 100, 1),
            flush=True,
        )
    dest = "pilot" if partial else part
    write(ROOT / "reports" / dest / "gate.json", dict(cells=results, design=design))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("dev", "test", "register"))
    cli.add_argument("--partial", action="store_true")
    a = cli.parse_args()
    if a.part == "register":
        print(lock())
    else:
        report(a.part, a.partial)
