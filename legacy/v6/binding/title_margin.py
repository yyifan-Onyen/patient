"""Post hoc audit of identifiability from the published monthly training labels.

We enumerate alternate binary dictionaries with an admissible lower
bound on how many profiles they would contradict. Only integer matrix
entries are used. This verifier does not call the fitted count solver.
"""

import re
from argparse import ArgumentParser
from itertools import product

import numpy as np

from . import multi_daily as daily
from . import multi_source as d
from . import title_plan as lock
from .assessment import identity
from .freeze import commit, hashof, load


def public(text):
    positive = {}
    report = {}
    key = day = None
    for s in text.splitlines():
        if s.startswith("## "):
            key = s[3:]
        elif s.startswith("#### "):
            day = s.split()[1]
        elif key == "Plans and Intentions" and s in {"- Social activity planned.", "- No social activity planned."}:
            assert day not in positive
            positive[day] = s.startswith("- Social")
        elif key == "Daily Self-Reports" and s.startswith("- Social: "):
            assert day not in report
            word = re.split(r", |\.", s[10:], maxsplit=1)[0]
            report[day] = None if word == "no activities" else word
    dates = sorted(report)
    assert len(dates) == 30 and dates == sorted(positive)
    return [positive[t] for t in dates], [report[t] for t in dates]


def matrices(texts, words):
    n = len(texts)
    table = np.zeros((3, n, len(words)), np.int16)
    plans = np.zeros(n, np.int16)
    for i, text in enumerate(texts):
        mask, day = public(text)
        for j, w in enumerate(day):
            if mask[j] and j >= 16:
                plans[i] += 1
            if w is not None:
                k = words.index(w)
                table[2, i, k] += 1
                if not mask[j]:
                    table[1, i, k] += 1
                elif j >= 16:
                    table[0, i, k] += 1
    return table, plans


def discretize(z, p):
    pairs, free, total = z
    c = np.select([p == 0, pairs / p.clip(min=1) > 0.5, pairs / p.clip(min=1) >= 0.25], [3, 2, 1], default=0)
    f = np.select([total == 0, free < 4, free < 7], [3, 0, 1], default=2)
    return np.stack((c, f), axis=0)


def distance(table, plans, target, base):
    n = len(base)
    assert np.array_equal(discretize(table @ base, plans).T, target)
    # Label attainable iff it lies between endpoint bins, except for
    # the no-activity outcome, for which total count has to be zero.
    truth = target.T
    counts = table @ base
    wrong = []
    for i, b in enumerate(base):
        wrong.append(np.any(discretize(counts + table[:, :, i] * (1 - 2 * int(b)), plans) != truth, axis=0).sum())
    best = min(wrong)
    order = np.argsort(-np.asarray(wrong), kind="stable")
    path = np.array(base)
    examined = 0
    pruned = 0
    ties = 0
    example = None
    candidates = []

    def explore(i, low, high):
        nonlocal best, examined, pruned, ties, example
        if i == n:
            errors = np.any(discretize(low, plans) != truth, axis=0)
            val = int(errors.sum())
            examined += 1
            if np.array_equal(base, path):
                assert not val
                return
            if val < best:
                best = val
                ties = 0
                candidates.clear()
            if val == best:
                example = path.tolist()
                ties += 1
                candidates.append(np.flatnonzero(path != base).tolist())
            return
        a, b, h = low
        a1, b1, h1 = high
        denied = (
            ((truth[0] == 0) & (4 * a >= plans))
            | ((truth[0] == 1) & ((4 * a1 < plans) | (2 * a > plans)))
            | ((truth[0] == 2) & (2 * a1 <= plans))
        )
        denied |= (
            ((truth[1] == 3) & (h > 0))
            | ((truth[1] != 3) & (h1 == 0))
            | ((truth[1] == 0) & (b >= 4))
            | ((truth[1] == 1) & ((b1 < 4) | (b >= 7)))
            | ((truth[1] == 2) & (b1 < 7))
        )
        if np.sum(denied) > best:
            pruned += 1 << (n - i)
            return
        j = order[i]
        path[j] = 0
        explore(i + 1, low, high - table[:, :, j])
        path[j] = 1
        explore(i + 1, low + table[:, :, j], high)

    explore(0, np.zeros_like(counts), table.sum(2))
    assert pruned + examined == 2**n and ties == len(candidates) > 0
    return dict(
        mismatches=int(best),
        different=candidates,
        alternative=example,
        examined=examined,
        pruned=pruned,
        single=np.asarray(wrong).tolist(),
        ties=ties,
    )


def test():
    rng = np.random.default_rng(7211)
    for n in range(2, 9):
        for _ in range(10):
            table = np.zeros((3, 14, n), int)
            for j in range(14):
                for _ in range(24):
                    label = rng.integers(n)
                    table[2, j, label] += 1
                    table[rng.integers(2), j, label] += 1
            plans = table[0].sum(1)
            base = rng.integers(2, size=n)
            y = discretize(table @ base, plans).T
            result = distance(table, plans, y, base)
            dist = [
                np.any(y != discretize(table @ v, plans).T, axis=1).sum()
                for v in product((0, 1), repeat=n)
                if not np.array_equal(v, base)
            ]
            assert min(dist) == result["mismatches"] and dist.count(min(dist)) == result["ties"]
    print("70 small spaces agree with complete enumeration", flush=True)


def train():
    tag = lock.verify()
    cfg = load(lock.PLAN)
    results = {}
    for s in d.SEEDS:
        fit = cfg["dictionaries"][s]
        features, plans = matrices(daily.records(s, "train"), fit["words"])
        _, targets = d.public(s, "train")
        y = targets[:, [d.QUESTIONS.index("C2"), d.QUESTIONS.index("F1")]]
        z = distance(features, plans, y, np.asarray(fit["mask"]))
        assert z["mismatches"] >= 1
        results[s] = z
        print(s, z["mismatches"], z["ties"], z["examined"], z["different"][:5])
    doc = dict(code=identity(__file__), study=tag, values=results)
    commit(lock.r.HOME / "diagnostics" / (hashof(doc) + ".json"), doc)
    print(hashof(doc))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("test", "train"))
    arg = p.parse_args().action
    test() if arg == "test" else train()
