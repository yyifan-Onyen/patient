"""Redistribute specific denials at fixed probability of agreement.

Each vertex is a visible arrangement of three marked alternatives, with
a proposed value at a fixed position. An edge exchanges the contents of
that position and one other position and proposes the new value there.
All probability matrices here are indexed by positions, never by target.
"""

import itertools
import math

import numpy as np

N = 3
PERMS = tuple(itertools.permutations(range(N)))
POLICIES = ("read", "pool", "reciprocal", "project", "unlocked")
MIX = 0.01
ATOL = 1e-8


def swap(u, i, j):
    labels = list(PERMS[u])
    labels[i], labels[j] = labels[j], labels[i]
    return PERMS.index(tuple(labels))


def edges(i):
    for u in range(len(PERMS)):
        for j in range(N):
            if j == i:
                continue
            v = swap(u, i, j)
            if u < v:
                yield u, v, j


def projection(p):
    """Perron rescaling of the geometric mean across opposite directions.

    Requires a connected symmetric support and strictly positive weights on
    each directed edge of the support. No self-loops are needed.
    """
    assert p.ndim == 2 and p.shape[0] == p.shape[1]
    assert np.all(p >= 0) and np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
    assert np.array_equal(p > 0, p.T > 0)
    c = np.sqrt(p * p.T)
    value, axes = np.linalg.eigh(c)
    rho = value[-1]
    u = axes[:, -1] * np.sign(axes[0, -1])
    assert 0 < rho <= 1 + 1e-12 and u.min() > 0
    assert value[-1] > value[-2] and np.max(abs(c @ u - rho * u)) < 1e-10
    q = c * u[None, :] / (rho * u[:, None])
    assert max(abs(q.sum(axis=1) - 1)) < ATOL
    q /= q.sum(axis=1, keepdims=True)
    mask = p > 0
    gain = (q * q.T)[mask] / (p * p.T)[mask]
    assert gain.min() >= 1 - ATOL
    assert np.max(np.abs(gain * rho**2 - 1)) < ATOL
    assert np.allclose(q * u[:, None] ** 2, q.T * u[None, :] ** 2, atol=ATOL, rtol=0)
    return q, float(rho)


def probabilities(logscores):
    """Positive three-word distribution. No correctness labels are used."""
    scores = np.asarray(logscores, dtype=float)
    assert scores.shape == (len(PERMS), N) and np.isfinite(scores).all()
    ex = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (1 - MIX) * ex / ex.sum(axis=1, keepdims=True) + MIX / N


def adjusted(p):
    # Each output array is indexed by arrangement, proposed position and
    # returned position. Returning the proposed position means agreement.
    m = len(PERMS)
    assert np.all(p > 0) and p.shape == (m, N)
    out = {method: np.repeat(p[:, None], N, axis=1) for method in POLICIES}
    average = p.mean(axis=0)
    out["unlocked"][:] = average
    radii = []
    for i in range(N):
        matrix = np.zeros((m, m))
        left = p.copy()
        left[:, i] = 0
        mass = left.sum(axis=1)
        assert np.all(mass > 0)
        for u, v, j in edges(i):
            matrix[u, v] = p[u, j] / mass[u]
            matrix[v, u] = p[v, j] / mass[v]
        q, radius = projection(matrix)
        radii.append(radius)
        pair = np.sqrt(matrix * matrix.T)
        pair /= pair.sum(axis=1, keepdims=True)
        pooled = (left / mass[:, None]).mean(axis=0)
        for u, v, j in edges(i):
            for a, b in ((u, v), (v, u)):
                out["project"][a, i, j] = mass[a] * q[a, b]
                out["reciprocal"][a, i, j] = mass[a] * pair[a, b]
                out["pool"][a, i, j] = mass[a] * pooled[j]
    for method, tensor in out.items():
        assert np.all(tensor > 0)
        assert np.max(np.abs(tensor.sum(axis=2) - 1)) < 1e-10
        if method != "unlocked":
            assert np.array_equal(tensor.diagonal(axis1=1, axis2=2), p)
    return out, radii


def outcomes(table, target):
    """All six two-world episodes for one hidden target position."""
    assert 0 <= target < N
    r = []
    for i in range(N):
        for u, v, j in edges(i):
            if j == target:
                confirmed = [table[a, j, j] for a in (u, v)]
                repaired = [table[a, i, j] for a in (u, v)]
                false = [table[a, i, i] for a in (u, v)]
                r.append((math.prod(confirmed + repaired), *repaired, *confirmed, *false))
    assert len(r) == 6
    return np.array(r)


def exercise():
    """Check all edges, the optimum, label symmetries and a negative control."""
    rng = np.random.default_rng(6301)
    for i in range(N):
        assert len(list(edges(i))) == 6
        assert sorted(swap(u, i, j) for u, v, j in edges(i)) == sorted(v for u, v, j in edges(i))
    for scale in (0.0, 0.5, 2.0, 20.0):
        for _ in range(100):
            p = probabilities(rng.normal(0, scale, (6, 3)))
            tables, radii = adjusted(p)
            assert min(radii) > 0
            for t in range(N):
                before, after = (outcomes(tables[k], t) for k in ("read", "project"))
                assert np.all(after[:, 0] >= (1 - ATOL) * before[:, 0])
                assert np.array_equal(before[:, 3:], after[:, 3:])
            perm = rng.permutation(3)
            keys = [PERMS.index(tuple(perm[list(a)])) for a in PERMS]
            v = adjusted(p[keys])[0]["project"]
            assert np.max(abs(tables["project"][keys] - v)) < ATOL
    # Identical distributions over positions give a reversible policy.
    p = probabilities(np.tile([0.1, -1.3, -3.4], (6, 1)))
    out, radii = adjusted(p)
    assert max(abs(r - 1) for r in radii) < 1e-12
    assert np.max(abs(out["project"] - out["read"])) < ATOL
    # Uniform clockwise bias on a cycle permits an independent exact solution.
    # A transition and the reverse on every edge have product z(1-z).
    for n, z in itertools.product((3, 4, 6, 12), (0.01, 0.1, 0.25, 0.4, 0.5)):
        p = z * np.roll(np.eye(n), 1, axis=1) + (1 - z) * np.roll(np.eye(n), -1, axis=1)
        q, rho = projection(p)
        assert abs(rho - 2 * math.sqrt(z * (1 - z))) < 1e-10
        assert np.max(abs(q[p > 0] - 0.5)) < 1e-10
    print("Validated 400 six-state readers, a reversible control and 20 biased cycles")


if __name__ == "__main__":
    exercise()
