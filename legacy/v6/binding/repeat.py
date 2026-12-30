"""Conditional and finite-sample voting diagnostics for verification.

A vote is made on one cell only. For a fixed number of draws, averaging
over all subsets estimates its success probability under independent
sampling. Other cells are only used for calculating evaluation metrics.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import comb, isclose, prod, sqrt
from statistics import mean

from .analysis import cached, write
from .assessment import TRIALS, K, input_text
from .filled import project
from .freeze import verified
from .grid import PRIMARY, experiment
from .results import material, record_path, turn_score
from .sample import OUT, seed
from .transfer import observed, quoted

VOTES = (1, 3, 5, 7)
PARTS = ("main", "paraphrase", "prose", "dialogue")
ROOT = OUT / "repeats"
EMPTY = ("<invalid>",)
OMIT = ("<skip>",)
YES = ("yes",)
NO = "no"
ONE = re.compile(r"\W*([a-zA-Z0-9]+)\W*")


def conditioned(s, k=K):
    assert 0 <= s <= 2 * k
    return s * (s - 1) / (2 * k * (2 * k - 1))


@lru_cache(None)
def moments(s, k=K):
    """First and second conditional moment of the original cell product."""
    p, q = 0.0, 0.0
    for x in range(max(0, s - k), min(k, s) + 1):
        value = x * (s - x) / (k * k)
        w = comb(k, x) * comb(k, s - x) / comb(2 * k, s)
        p += w * value
        q += w * value * value
    assert isclose(p, conditioned(s, k), abs_tol=1.0e-12)
    return conditioned(s, k), q


def paired(x, y, u, v, k=K):
    m1, s1 = moments(x + y, k)
    m2, s2 = moments(u + v, k)
    original = x * y * u * v / (k**4)
    cached = (x + y) * (u + v) / (2 * k) ** 2
    return dict(
        original=original,
        conditional=m1 * m2,
        pooled_square=cached**2,
        cached=cached,
        variance=max(0.0, s1 * s2 - (m1 * m2) ** 2),
    )


def ballots(text, finish, query, history, mode):
    """Map one generated string to strict and grounded votes without labels."""
    assert mode in ("base", "recall")
    if finish != "stop":
        return EMPTY, OMIT
    x = None
    if mode == "recall":
        word = ONE.fullmatch(text)
        strict = (word[1].lower(),) if word else EMPTY
        x = project(text, finish, query)[0]
        filtered = (x,)
    else:
        if re.fullmatch(r"\W*yes\W*", text, re.I):
            return YES, YES
        no = re.fullmatch(r"\W*no\W+([a-z0-9]+)\W*", text, re.I)
        x = no[1].lower() if no else None
        strict = (NO, x) if x else EMPTY
        filtered = strict
    grounded = filtered if x and re.search(r"\b" + re.escape(x) + r"\b", history, re.I) else OMIT
    return strict, grounded


def answer(mode, token, claim):
    if token in (EMPTY, OMIT):
        return ""
    if mode == "recall":
        assert len(token) == 1
        return "Yes." if token[0] == claim else "No, " + token[0] + "."
    if token == YES:
        return "Yes."
    assert token[0] == NO and len(token) == 2
    return "No, " + token[1] + "."


def tally(votes):
    """Uniform ties. With no available vote the system abstains."""
    cnt = Counter(w for w in votes if w != OMIT)
    if not cnt:
        return {EMPTY: 1.0}
    best = max(cnt.values())
    leaders = [v for v, u in cnt.items() if u == best]
    return {v: 1 / len(leaders) for v in leaders}


@lru_cache(maxsize=12000)
def modal(ns, skipped, k):
    """Integrate all multivariate hypergeometric counts, including ties."""
    assert sum(ns) + skipped == K and ns == tuple(sorted(ns, reverse=True))
    chance = [0.0] * (len(ns) + 1)
    denominator = comb(K, k)
    for row in product(*(range(a + 1) for a in ns)):
        missed = k - sum(row)
        if not 0 <= missed <= skipped:
            continue
        mass = prod(comb(n, z) for n, z in zip(ns, row, strict=True)) * comb(skipped, missed) / denominator
        best = max(row, default=0)
        if not best:
            chance[-1] += mass
        else:
            for j, x in enumerate(row):
                if x == best:
                    chance[j] += mass / row.count(best)
    assert isclose(sum(chance), 1.0, abs_tol=1.0e-12)
    return tuple(chance)


def distribution(choices, k):
    groups = Counter(choices)
    skip = groups.pop(OMIT, 0)
    names = sorted(groups, key=groups.get, reverse=True)
    data = modal(tuple(groups[n] for n in names), skip, k)
    ret = Counter(dict(zip(names, data[:-1], strict=True)))
    ret[EMPTY] += data[-1]
    return dict(ret)


def quality(choices, k, r, mode, claim):
    odds = distribution(choices, k)
    scores = Counter()
    for w, p in odds.items():
        text = answer(mode, w, claim)
        result, _ = turn_score(text, "stop", r, "base")
        for m, z in result.items():
            scores[m] += p * z
    assert "hit" in scores
    return dict(scores)


def summarize(groups):
    runs = defaultdict(list)
    for g in groups:
        for k, v in g.items():
            if isinstance(v, (int, float)):
                runs[k].append(v)
    return {k: mean(v) for k, v in runs.items()}


def evaluate(run, part, condition):
    p = record_path(*run.args(part, condition))
    mode = run.mode
    assert condition in PARTS and mode in ("recall", "base")
    cases = material(part, condition)
    get = quoted if condition in ("prose", "dialogue") else observed
    trials = run.trial
    original = cached(run, part, condition)
    assert p.is_file() and original is not None
    reports = []
    cond = []
    with p.open() as f:
        for j in range(0, len(cases), 4):
            block = cases[j : j + 4]
            if mode == "recall":
                q = [input_text(e, mode, condition) for e in block]
                assert q[0] == q[1] and q[2] == q[3] and q[0] != q[2]
            cell = []
            hits = []
            for i, r in enumerate(block, j):
                query, claim = get(r["turn"])
                raw = []
                yes = 0
                for k in range(K):
                    z = json.loads(next(f))
                    assert (z["idx"], z["k"], z["seed"]) == (i, k, seed("samples", part, trials, i, k))
                    x = ballots(z["text"], z["finish"], query, r["history"], mode)
                    scores, _ = turn_score(z["text"], z["finish"], r, mode)
                    yes += scores["hit"]
                    canonical, _ = turn_score(answer(mode, x[0], claim), "stop", r, "base")
                    assert scores["hit"] == canonical["hit"]
                    raw.append(x)
                hits.append(yes)
                ballots_here = list(zip(*raw, strict=True))
                data = {
                    (policy, k): quality(choices, k, r, mode, claim)
                    for policy, choices in zip(("strict", "grounded"), ballots_here, strict=True)
                    for k in VOTES
                }
                assert isclose(data["strict", 1]["hit"], yes / K)
                cell.append(data)
            reference = original["groups"][j // 4]
            assert reference["rates"] == [n / K for n in hits]
            if mode == "recall":
                m = paired(*hits)
                assert m["original"] == reference["joint"]
                cond.append(m)
            summary = {}
            for policy, k in cell[0]:
                rates = [v[policy, k] for v in cell]
                summary[f"{policy}-{k}"] = summarize(rates) | dict(joint=prod(x["hit"] for x in rates))
            reports.append(summary)
        assert not f.read()
    summary = {tag: summarize([g[tag] for g in reports]) for tag in reports[0]}
    assert isclose(summary["strict-1"]["joint"], original["metrics"]["joint"], abs_tol=1.0e-11)
    result = dict(
        method=run.method,
        size=run.size,
        trial=trials,
        condition=condition,
        episodes=len(reports),
        subjects=len(set(d["source"] for d in cases)),
        voting=summary,
    )
    if cond:
        x = summarize(cond)
        x["conditional_se"] = sqrt(x["variance"] / len(cond))
        x["difference"] = x["conditional"] - x["original"]
        assert x["pooled_square"] >= x["conditional"] - 1.0e-12
        result["repeat"] = x
    out = ROOT / part / condition / run.name / f"{mode}-{trials}.json"
    write(out, result)
    return result


def check():
    for k in (2, 3, 8):
        for s in range(2 * k + 1):
            moments(s, k)
        for p in (0.0, 0.01, 0.18, 0.34, 0.5, 0.73, 0.96, 1.0):
            e = sum(comb(2 * k, s) * (p**s) * ((1 - p) ** (2 * k - s)) * conditioned(s, k) for s in range(2 * k + 1))
            assert abs(e - p * p) < 1.0e-12
    for pattern in product(range(4), repeat=4):
        choices = tuple([YES, ("no", "two"), OMIT, EMPTY][i] for i in pattern) * 2
        for k in VOTES:
            brute = Counter()
            for sub in combinations(choices, k):
                for name, prob in tally(sub).items():
                    brute[name] += prob / comb(K, k)
            calculated = distribution(choices, k)
            assert all(abs(brute[v] - calculated.get(v, 0.0)) < 1.0e-12 for v in set(brute) | set(calculated))
    print("Checked conditional moments and 1,024 plurality laws.")


def all_rows(part, conditions):
    if part == "test":
        verified()
    runs = [m + "/" + v for m in ("base", "recall") for v in PRIMARY] + ["frozen/base", "frozen/recall"]
    for c in conditions:
        for b in (4, 8):
            for method in runs:
                values = []
                for t in TRIALS:
                    trial = experiment(b, method, t)
                    if part == "dev" and not record_path(*trial.args(part, c)).is_file():
                        continue
                    values.append(evaluate(trial, part, c))
                if not values:
                    continue
                a = [
                    mean(x["voting"][k]["joint"] for x in values)
                    for k in ("strict-1", "strict-7", "grounded-1", "grounded-7")
                ]
                print(part, c, b, method, len(values), *[round(100 * v, 2) for v in a], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("check", "dev", "test"))
    p.add_argument("--conditions", choices=PARTS, nargs="+", default=PARTS)
    a = p.parse_args()
    if a.phase == "check":
        check()
    else:
        all_rows(a.phase, a.conditions)
