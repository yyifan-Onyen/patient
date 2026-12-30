"""Replay the original draw indices for complete training examples.

Only this independent check reads within-stream order. The primary estimator
uses reward counts. Each trial is a separate pool of nominally 32 replies
per cell. All removals of duplicate seeds precede the order check.
"""

import itertools
from math import comb

import numpy as np

B = 32


def waiting(sequence, event):
    """Completion on the prefixes actually recorded. Return B+1 on failure."""
    seen = set()
    for i, c in enumerate(sequence):
        seen.add(c)
        if (event == "hit" and "1" in seen) or (event == "mixed" and len(seen) == 2):
            return i + 1
    return B + 1


def law(sequence, event, k):
    """Independent formula via the last draw's identity."""
    n = len(sequence)
    s = sequence.count("1")
    assert n >= B - (k - 1) and event in ("hit", "mixed")
    mass = np.zeros(B + 1, dtype=float)
    for j in range(1, min(n, B) + 1):
        # The subset has exactly one success and it is last. For a
        # change of grade allow the opposite case as well (j>=2).
        a = s * comb(n - s, j - 1)
        if event == "mixed":
            a = 0 if j == 1 else a + (n - s) * comb(s, j - 1)
        mass[j] = a / (j * comb(n, j))
    assert mass.min() >= 0 and mass.sum() <= 1 + 1.0e-12
    return mass


def conditional(streams, event):
    pmf = np.ones(1)
    for row in streams:
        pmf = np.convolve(pmf, law(row, event, len(streams)))[: B + 1]
    chance = float(pmf.sum())
    assert 0 <= chance <= 1 + 1.0e-12
    return min(1.0, chance)


def direct_simulation(streams, event, order):
    """An on-line policy that observes one reward, then selects another call."""
    wanted = set("1" if event == "hit" else "01")
    heads = [0] * len(streams)
    remaining = [set(wanted) for _ in streams]
    used = 0
    for i in itertools.cycle(order):
        if not remaining[i]:
            continue
        if heads[i] >= len(streams[i]):
            return False
        reward = streams[i][heads[i]]
        heads[i] += 1
        remaining[i].discard(reward)
        used += 1
        if not any(remaining):
            return True
        if used == B:
            return False


def randomization(observed, chances):
    """Two-sided absolute deviations from E[count] under independent permutations."""
    mass = np.ones(1, dtype=np.longdouble)
    for q in chances:
        mass = np.convolve(mass, np.array([1.0 - q, q], dtype=np.longdouble))
    mu = sum(chances)
    assert abs(mass.sum() - 1) < 1.0e-12 and abs(float(mass @ np.arange(len(mass))) - mu) < 1.0e-9
    k = np.arange(len(mass))
    exact = float(mass[abs(k - mu) >= abs(observed - mu) - 1.0e-10].sum())
    return min(1.0, exact)


def groups(rows, condition):
    if condition != "merged":
        return [s.replace(".", "") for s in rows]
    # Identical masked requests. Alternate within draw index, before
    # excluding overlaps. Each stream remains confined to one history.
    return ["".join(c for v in zip(a, b, strict=True) for c in v if c != ".") for a, b in (rows[:2], rows[2:])]


def replay(catalog):
    answer = {}
    for b, kind, event, trial in itertools.product(
        (4, 8), ("direct", "recall", "merged"), ("hit", "mixed"), (127, 137, 147)
    ):
        mode = "base" if kind == "direct" else "recall"
        runs = catalog[f"{b}/{mode}/{trial}"]
        assert len(runs) == 1024
        observed = 0
        chances = []
        for j in range(0, len(runs), 4):
            seq = groups(runs[j : j + 4], kind)
            target = sum(waiting(x, event) for x in seq) <= B
            assert direct_simulation(seq, event, range(len(seq))) == target
            assert direct_simulation(seq, event, range(len(seq) - 1, -1, -1)) == target
            chances.append(conditional(seq, event))
            observed += int(target)
        key = f"{b}/{kind}/{event}/{trial}"
        answer[key] = dict(count=observed, expected=sum(chances), tail=randomization(observed, chances))
    assert len(answer) == 36
    maximum = 0.0
    for j, x in enumerate(sorted(answer.values(), key=lambda d: d["tail"])):
        maximum = max(maximum, min(1.0, (len(answer) - j) * x["tail"]))
        x["holm"] = maximum
    return answer


def toy():
    # Shorten the effective distinction by checking the mass at low
    # indices against all direct choices of the position of a single 1.
    for n in (29, 32, 40):
        for event in ("hit", "mixed"):
            vals = ["0" * i + "1" + "0" * (n - 1 - i) for i in range(n)]
            actual = [waiting(v, event) for v in vals]
            expected = law(vals[0], event, 4)
            np.testing.assert_allclose(expected, [actual.count(i) / n for i in range(B + 1)], atol=1.0e-14, rtol=0.0)
    assert randomization(0, [0.5, 0.5]) == 0.5
    assert randomization(1, [0.5, 0.5]) == 1.0
    assert randomization(0, [0.0, 0.0]) == 1.0
    print("ordered and last-draw checks passed")


if __name__ == "__main__":
    toy()
