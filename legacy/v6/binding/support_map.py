"""Offline prompt-level coverage and mixed-reward probabilities.

For a class and size, 512 distinct training prompts each have 96 independent
samples available from three offline pools. Every calculation is made on a
fixed base model. These draws do not influence GRPO scheduling or training.
"""

import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb, fsum, sqrt
from statistics import mean

from .analysis import write
from .assessment import TRIALS, K, identity
from .coupled import plan
from .curriculum import build, priors
from .diagnostics import infer
from .imbalance import association
from .matched import balanced
from .sample import OUT, seed
from .task import cases, evaluate, standard, train_reward, user

ROOT = OUT / "diagnostics" / "coverage"
METHODS = ("paired", "shuffle", "exact", "uniform", "vanilla", "hard", "uncertain", "opportunity", "decoupled", "own")
BUDGETS = (1, 2, 4, 8, 16, 32, 64, 96)


def rate(s, n, k):
    denom = comb(n, k)
    return (denom - comb(n - s, k) - comb(s, k)) / denom


def covered(s, n, k):
    return (comb(n, k) - comb(n - s, k)) / comb(n, k)


@lru_cache(None)
def signal(s, n, k):
    """Expected standard deviation conditional on the observed successes."""
    denom = comb(n, k)
    return fsum(
        comb(s, j) * comb(n - s, k - j) / denom * sqrt(j * (k - j)) / k
        for j in range(max(1, k - (n - s)), min(s, k - 1) + 1)
    )


def projection(correct, yes, n, k, true):
    if true:
        assert correct == yes
        return signal(correct, n, k)
    assert 0 <= yes <= n - correct
    if correct == n:
        return 0.0
    return -yes / (n - correct) * signal(correct, n, k)


def sample(b, rows):
    files = {}
    info = [Counter() for _ in rows]
    stats = [Counter() for _ in rows]
    seeds = [set() for _ in rows]
    for t in TRIALS:
        path = OUT / f"train-{b}-base-{t + 100}.jsonl"
        files[path.name] = identity(str(path))
        with path.open() as stream:
            for i, r in enumerate(rows):
                digest = hashlib.sha256(user(r, "base").encode()).hexdigest()
                for k in range(32):
                    x = json.loads(next(stream))
                    v = seed("samples", "train", t + 100, i, k)
                    assert (x["idx"], x["k"], x["seed"], x["prompt_hash"]) == (i, k, v, digest)
                    assert v not in seeds[i]
                    seeds[i].add(v)
                    text = x["text"]
                    stop = x["finish"] == "stop"
                    a = int(stop and train_reward(text, r))
                    strict = int(stop and evaluate(text, r)["hit"])
                    y = int(stop and standard(text) == "yes")
                    info[i].update(n=1, train=a, yes=y, strict=strict, disagreement=int(a != strict))
                    stats[i][t] += a
            assert not stream.read()
    assert all(d["n"] == 96 for d in info)
    return info, stats, files


def scheduled(rows, b):
    for t in TRIALS:
        q = priors(rows, b, t, "base")
        for method in METHODS:
            if method == "exact":
                schedule = balanced(rows, t, q)
            elif method in ("opportunity", "decoupled", "own"):
                schedule = plan(rows, q, method, t, "base")
            else:
                schedule = build(rows, method, t, q)
            name = OUT / f"base-{b}-{method}-{t}" / "spec.json"
            if name.is_file():
                doc = json.loads(name.read_bytes())
                assert schedule["schedule"] == doc["plan"]["schedule"]
            yield method, t, schedule["schedule"]


def class_report(rows, info, which, indices):
    counts = [info[i][which] for i in indices]
    n = info[indices[0]]["n"]
    pop = n * len(counts)
    total = sum(counts)
    p = total / pop
    f = mean(s * (s - 1) / (n * (n - 1)) for s in counts)
    probabilities = [s / n for s in counts]
    mean_squared = (sum(probabilities) ** 2 - sum(v**2 for v in probabilities) + len(counts) * f) / len(counts) ** 2
    between = f - mean_squared
    pooled = p * (1.0 - p)
    seen = Counter(s for s in counts if s > 0)
    response_distribution = sorted(counts, reverse=True)
    values = {}
    for k in BUDGETS:
        actual = mean(rate(s, n, k) for s in counts)
        support = mean(covered(s, n, k) for s in counts)
        # Chance of mixed rewards when pooling all responses and shuffling
        # across prompts, conditional on exactly the observed sample.
        shuffle = rate(total, pop, k)
        mixed_signals = [rate(s, n, k) for s in counts]
        by_id = defaultdict(list)
        for i, v in zip(indices, mixed_signals, strict=True):
            by_id[rows[i]["source"]].append(v)
        ci = infer([mean(q) for q in by_id.values()])
        values[k] = dict(
            mixed=actual,
            coverage=support,
            shuffled=shuffle,
            homogeneous=1.0 - (1.0 - p) ** k - p**k,
            per_eight=actual * 8 / k,
            lower=ci["lo"],
            upper=ci["hi"],
        )
    return dict(
        n=len(indices),
        count=total,
        rate=p,
        zero=counts.count(0),
        perfect=counts.count(n),
        any_success=sum(seen.values()),
        top10=sum(response_distribution[:10]) / max(total, 1),
        effective_prompts=total**2 / sum(x * x for x in counts) if total else 0.0,
        histogram=dict(sorted(Counter(counts).items())),
        curves=values,
        between=between,
        same_prompt_corr=between / pooled if pooled else None,
    )


def exposure(rows, info, sched):
    variants = []
    for i in sched:
        d = info[i]
        b = rows[i]["match"]
        s, y, n = d["train"], d["yes"], d["n"]
        m = rate(s, n, K)
        sign = projection(s, y, n, K, b)
        variants.append((b, m, sign, s / n))
    return dict(
        true=mean(t[0] for t in variants),
        positive=mean(t[2] if t[0] else 0.0 for t in variants),
        negative=mean(t[2] if not t[0] else 0.0 for t in variants),
        signal=mean(t[2] for t in variants),
        mixed=mean(t[1] for t in variants),
        correct=mean(t[3] for t in variants),
        informative_false=mean(t[1] if not t[0] else 0.0 for t in variants),
        informative_true=mean(t[1] if t[0] else 0.0 for t in variants),
        total=len(sched),
    )


def report(b):
    rows = cases("train")
    info, stats, files = sample(b, rows)
    tables = {}
    for value, label in ((True, "confirm"), (False, "correct")):
        indices = [i for i, x in enumerate(rows) if x["match"] == value]
        r = {f: class_report(rows, info, f, indices) for f in ("strict", "train")}
        r["seeds"] = {
            str(t): dict(
                positive=sum(stats[i][t] > 0 for i in indices), mixed=mean(rate(stats[i][t], 32, K) for i in indices)
            )
            for t in TRIALS
        }
        r["by_level"] = {
            j: dict(
                available=sum(info[i]["strict"] > 0 for i in indices if rows[i]["level"] == j),
                successes=sum(info[i]["strict"] for i in indices if rows[i]["level"] == j),
                prompts=sum(rows[i]["level"] == j for i in indices),
            )
            for j in range(4)
        }
        tables[label] = r
        d = r["train"]
        z = d["curves"][K]
        print(
            b,
            label,
            "train accuracy, mixed, shuffled",
            *[round(100 * v, 2) for v in (d["rate"], z["mixed"], z["shuffled"])],
            "strict coverage",
            r["strict"]["any_success"],
            "top10",
            round(r["strict"]["top10"], 3),
            flush=True,
        )
        print(b, label, "levels", r["by_level"], flush=True)
    protocols = defaultdict(dict)
    for method, t, ids in scheduled(rows, b):
        protocols[method][t] = exposure(rows, info, ids)
    for name, rec in protocols.items():
        print(
            b,
            name,
            "positive, negative, net, informative corrections",
            *[
                round(mean(z[k] for z in rec.values()), 4)
                for k in ("positive", "negative", "signal", "informative_false")
            ],
            flush=True,
        )
    doc = dict(
        size=b,
        tables=tables,
        schedule=protocols,
        hashes=files,
        draws=96,
        prompts=len(rows),
        disagree=sum(w["disagreement"] for w in info),
    )
    write(ROOT / f"{b}.json", doc)


def checks():
    for n in (4, 8, 10):
        for s in range(n + 1):
            for y in range(n - s + 1):
                r = [1] * s + [0] * (n - s)
                agree = [0] * (n - y) + [1] * y
                for k in range(1, n + 1):
                    values = []
                    mixed = []
                    positive = []
                    for indices in combinations(range(n), k):
                        z = [r[i] for i in indices]
                        positive.append(bool(sum(z)))
                        mixed.append(0 < sum(z) < k)
                        values.append(association(z, [agree[i] for i in indices]))
                    assert abs(projection(s, y, n, k, False) - mean(values)) < 1.0e-12
                    assert abs(rate(s, n, k) - mean(mixed)) < 1.0e-12
                    assert abs(covered(s, n, k) - mean(positive)) < 1.0e-12
    print("All direct subset checks passed.", flush=True)


if __name__ == "__main__":
    checks()
    for b in (4, 8):
        report(b)
