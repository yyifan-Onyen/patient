"""Does paired practice prioritize a cell that can rescue an entire episode?

A fixed training list, independent diagnostic samples, and no model change.
Use one fresh episode to score the intervention and eight independent draws
to check for both reward values. All diagnostics concern the direct interface.
"""

import json
import math
from collections import Counter, defaultdict
from functools import lru_cache

from .assessment import TRIALS, K, identity
from .coupled import plan
from .curriculum import build, priors
from .direction import read as signal
from .freeze import commit, hashof
from .matched import balanced
from .sample import OUT, seed
from .support_map import rate, sample
from .task import cases, train_reward

ROOT = OUT / "diagnostics" / "opportunity"
METHODS = (
    "uniform",
    "hard",
    "uncertain",
    "paired",
    "shuffle",
    "exact",
    "opportunity",
    "decoupled",
    "own",
    "signal",
    "signalshuffle",
)
EFFECTS = ("rescue", "both", "mixed")
# Two sizes, two primary schedules, two quantities per schedule, two tails.
TAIL = 0.05 / 16


@lru_cache(None)
def collisions():
    loc = defaultdict(list)
    for part, n in (("train", 1024), ("dev", 960), ("test", 3840)):
        runs = list(TRIALS)
        if part == "train":
            runs += [t + 100 for t in TRIALS]
        for t in runs:
            for i in range(n):
                for k in range(K if t < 100 else 32):
                    loc[seed("samples", part, t, i, k)].append([part, t, i, k])
    clashes = {str(s): a for s, a in loc.items() if len(a) > 1}
    assert all(sum(t < 100 for _, t, _, _ in a) <= 1 for a in clashes.values())
    return clashes


def diagnostic(b, rows):
    info, _, files = sample(b, rows)
    drop = {int(s) for s in collisions()}
    removed = 0
    old = [dict(v) for v in info]
    for t in TRIALS:
        path = OUT / f"train-{b}-base-{t}.jsonl"
        files[path.name] = identity(str(path))
        with path.open() as stream:
            for i in range(len(rows)):
                for k in range(K):
                    y = json.loads(next(stream))
                    assert y["seed"] == seed("samples", "train", t, i, k)
            assert not stream.read()
        with (OUT / f"train-{b}-base-{t + 100}.jsonl").open() as stream:
            for line in stream:
                x = json.loads(line)
                if x["seed"] in drop:
                    i = x["idx"]
                    v = int(x["finish"] == "stop" and train_reward(x["text"], rows[i]))
                    info[i]["train"] -= v
                    info[i]["n"] -= 1
                    removed += 1
    assert removed == sum(t >= 100 for a in collisions().values() for _, t, _, _ in a)
    assert min(v["n"] for v in info) >= 90
    return info, old, files


def estimates(counts, k=K):
    """Disjoint samples for the failed focal reply and the focal group."""
    assert len(counts) == 4
    result = []
    for i, (s, n) in enumerate(counts):
        assert n >= k + 1 and 0 <= s <= n
        rescue = (n - s) / n * math.prod(x / y for j, (x, y) in enumerate(counts) if i != j)
        both = rescue * rate(s, n - 1, k) if s < n else 0.0
        mixed = rate(s, n, k)
        assert 0 <= both <= rescue <= 1 and both <= mixed + 1e-12
        result.append((rescue, both, mixed))
    assert sum(x[0] for x in result) < 1 + 1e-12
    return result


def bernoulli(x, y):
    assert 0 <= x <= 1 and 0 < y < 1

    def term(p, q):
        return 0.0 if p == 0 else p * math.log(p / q)

    return term(x, y) + term(1 - x, 1 - y)


def interval(v, n, tail=TAIL):
    """Weighted Bernoulli Chernoff inversion, valid for the conditional mean statistic."""
    assert n >= 1 and 0 <= v <= 1 and 0 < tail < 1
    r = math.log(1 / tail) / n
    side = []
    for end in (0.0, 1.0):
        a, b = v, end
        for _ in range(85):
            midpoint = (a + b) / 2
            if midpoint in (a, b):
                break
            if bernoulli(v, midpoint) >= r:
                b = midpoint
            else:
                a = midpoint
        side.append(b)
    return side


def weigh(mass, values, n, limit=False):
    assert math.isclose(sum(mass), 1.0) and len(mass) == len(values)
    groups = [sum(mass[i : i + 4]) for i in range(0, len(mass), 4)]
    y = {}
    for k, label in enumerate(EFFECTS):
        score = math.fsum(w * v[k] for w, v in zip(mass, values, strict=True))
        y[label] = score
        if limit and k in (0, 1):
            blocks = n // (1 if k == 0 else K + 1)
            y[label + "_ci"] = interval(score, blocks / max(groups))
    y["max_mass"] = max(groups)
    return y


def compute(info):
    return [v for i in range(0, len(info), 4) for v in estimates([(x["train"], x["n"]) for x in info[i : i + 4]])]


def schedules(b, t, rows):
    q = priors(rows, b, t, "base")
    truth = build(rows, "paired", t, q)["schedule"]
    for method in METHODS:
        if method == "exact":
            r = balanced(rows, t, q)
        elif method in ("opportunity", "own", "decoupled"):
            r = plan(rows, q, method, t, "base")
        elif method.startswith("signal"):
            r = signal(b, t, method)
        else:
            r = build(rows, method, t, q)
        path = OUT / f"base-{b}-{method}-{t}" / "spec.json"
        if path.is_file():
            assert r["schedule"] == json.loads(path.read_bytes())["plan"]["schedule"]
        seq = [x for i, x in enumerate(r["schedule"]) if i % 32 >= 16]
        assert len(seq) == 1536 and all(
            v == 96 for v in Counter((rows[i]["rel"], rows[i]["cell"]) for i in seq).values()
        )
        assert all(x == truth[j] for j, x in enumerate(r["schedule"]) if j % 32 < 16)
        yield method, seq


def evaluate(b):
    rows = cases("train")
    info, old, files = diagnostic(b, rows)
    fresh = compute(info)
    unfiltered = compute(old)
    n = min(v["n"] for v in info)
    details = {t: dict(schedules(b, t, rows)) for t in TRIALS}
    result = {}
    for m in METHODS:

        def stats(selected, values=fresh, limit=False, m=m):
            counts = Counter(i for t in selected for i in details[t][m])
            total = sum(counts.values())
            return weigh([counts[i] / total for i in range(len(rows))], values, n, limit)

        summary = stats(TRIALS, limit=m in ("paired", "shuffle"))
        alt = stats(TRIALS, unfiltered)
        result[m] = dict(average=summary, original=alt, trials=[stats([t]) for t in TRIALS])
        print(
            b,
            m,
            *(round(1000 * summary[k], 4) for k in EFFECTS),
            *[k + str([round(1000 * v, 4) for v in summary[k]]) for k in ("rescue_ci", "both_ci") if k in summary],
        )
    checks = dict()
    for label, k in zip(EFFECTS, range(len(EFFECTS)), strict=True):
        sums = [sum(x[k] for x in fresh[i : i + 4]) for i in range(0, len(rows), 4)]
        checks[label] = dict(nonzero=sum(x > 0 for x in sums), sum=sum(sums))
    res = dict(
        size=b,
        files=files,
        conditions=METHODS,
        k=K,
        probabilities=result,
        training=checks,
        n_min=n,
        draws=sum(v["n"] for v in info),
        hash=hashof(details),
        collisions=collisions(),
        change=max(abs(u["average"][k] - u["original"][k]) for u in result.values() for k in EFFECTS),
    )
    commit(ROOT / f"diagnosis-{b}.json", res)
    print(b, checks, "largest change", res["change"])
    return res


if __name__ == "__main__":
    assert __debug__
    for size in (4, 8):
        evaluate(size)
