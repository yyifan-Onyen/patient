"""Sharp deterministic bounds for a shared fallback of known quality.

Each episode has two distinct masked inputs with independent, unconstrained
possible deterministic completions. Columns order them as 00, 01, 10, 11.
We can require the number of recovered histories or recovered pairs, or
both simultaneously. The last case has an exact O(n log n) algorithm.
Everything up to the last division uses integral arithmetic.
"""

import heapq
import itertools
from collections import defaultdict

import numpy as np


def heaps(values, count):
    """Sum of the largest count entries in each sufficiently long prefix."""
    assert 0 <= count <= len(values)
    selected = []
    total = 0
    out = [0 if count == 0 else None]
    for u in values:
        if len(selected) < count:
            heapq.heappush(selected, u)
            total += u
        elif count and selected[0] < u:
            total += u - heapq.heapreplace(selected, u)
        out.append(total if len(selected) == count else None)
    return out


def forced(corners, hit, both):
    """Maximize given exact counts of recovered inputs and recovered pairs.

    For a one-hit episode retain the better orientation. Subtract these
    offers. To assign a fixed number of zeroes and twos, sort episodes by
    the difference between the zero and two scores. A two placed before
    a zero may exchange places at no loss. Thus an optimal cut exists.
    """
    n = len(corners)
    zero = n + both - hit
    single = hit - 2 * both
    assert n > 0 and min(zero, single, both) >= 0 and zero + single + both == n
    base = [max(v[1:3]) for v in corners]
    a = [v[0] - z for v, z in zip(corners, base, strict=True)]
    b = [v[3] - z for v, z in zip(corners, base, strict=True)]
    order = sorted(range(n), key=lambda i: b[i] - a[i])
    left = heaps([a[i] for i in order], zero)
    right = heaps([b[i] for i in reversed(order)], both)
    gain, cut = max((left[i] + right[n - i], i) for i in range(zero, n - both + 1))
    choose = [int(v[1] >= v[2]) + 2 * int(v[1] < v[2]) for v in corners]
    for idx in heapq.nlargest(zero, order[:cut], key=a.__getitem__):
        choose[idx] = 0
    for idx in heapq.nlargest(both, order[cut:], key=b.__getitem__):
        choose[idx] = 3
    assert [choose.count(i) for i in [0, 3]] == [zero, both]
    final = sum(base) + gain
    assert final == sum(v[k] for k, v in zip(choose, corners, strict=True))
    return final, choose


def paired(corners, both):
    """Fix only the number of completely rescued episodes."""
    base = [max(z[:3]) for z in corners]
    gains = [v[3] - z for v, z in zip(corners, base, strict=True)]
    assert 0 <= both <= len(corners)
    return sum(base) + sum(heapq.nlargest(both, gains))


def by_hits(corners):
    """All optima subject only to hit counts. Quadratic time and linear memory."""
    n = len(corners)
    top = max(abs(v) for row in corners for v in row)
    assert n > 0 and top * n < 2**58
    costs = np.empty(1 + 2 * n, dtype=np.int64)
    costs[0] = 0
    off = -(2**61)
    for j, (a, b, c, d) in enumerate(corners):
        size = 2 * j + 1
        # Every entry from 0 to 2j is reachable.
        prev = costs[:size].copy()
        costs[:size] += a
        costs[size : size + 2] = off
        np.maximum(costs[1 : size + 1], prev + max(b, c), out=costs[1 : size + 1])
        np.maximum(costs[2 : size + 2], prev + d, out=costs[2 : size + 2])
    return costs.tolist()


def solve(corners, hit, both):
    n = len(corners)
    assert all(len(z) == 4 and all(type(u) is int for u in z) for z in corners)
    assert n > 0
    neg = [[-v for v in row] for row in corners]
    low, assignment = forced(neg, hit, both)
    high, witness = forced(corners, hit, both)
    out = dict(
        either=[-low, high],
        hits=[-by_hits(neg)[hit], by_hits(corners)[hit]],
        joint=[-paired(neg, both), paired(corners, both)],
        unrestricted=[sum(min(z) for z in corners), sum(max(z) for z in corners)],
    )
    for label in ("hits", "joint"):
        x, y = out[label]
        assert out["unrestricted"][0] <= x <= -low <= high <= y <= out["unrestricted"][1]
    return out, assignment, witness


def demo():
    """Check against labeled enumerations and larger square assignments."""
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(80871)
    tried = 0
    nassign = 0
    for n in range(1, 7):
        for j in range(20):
            xs = rng.integers(-j, j + 1, (n, 4)).tolist()
            fixed = defaultdict(list)
            joint = defaultdict(list)
            hits = defaultdict(list)
            for version in itertools.product(range(4), repeat=n):
                cost = sum(z[k] for z, k in zip(xs, version, strict=True))
                p = version.count(3)
                h = sum(k.bit_count() for k in version)
                fixed[h, p].append(cost)
                joint[p].append(cost)
                hits[h].append(cost)
                tried += 1
            for (h, p), offers in fixed.items():
                out, _, _ = solve(xs, h, p)
                for name, choices in [("either", offers), ("joint", joint[p]), ("hits", hits[h])]:
                    assert out[name] == [min(choices), max(choices)]
                nassign += 1
    print("exact brute force", tried, "entries", nassign, "cases")
    large = 0
    for n in (9, 64, 157, 954, 960):
        for _ in range(6):
            a, b, c = map(int, rng.multinomial(n, [0.3, 0.4, 0.3]))
            mat = rng.integers(-12288, 12289, (n, 4))
            u = mat[:, [0, 1, 3]].copy()
            u[:, 1] = mat[:, 1:3].max(axis=1)
            square = np.repeat(u, [a, b, c], axis=1)
            optimum = int(square[linear_sum_assignment(square, maximize=True)].sum())
            assert forced(mat.tolist(), b + 2 * c, c)[0] == optimum
            large += 1
    print("large assignments", large, "all exact")
    return tried, nassign, large


if __name__ == "__main__":
    demo()
