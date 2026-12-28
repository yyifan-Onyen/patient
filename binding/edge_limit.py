"""Largest attainable gain on one correction pair, protecting all pairs.

No reference position is passed to a policy. The inputs are three-word
probabilities for each of the six public arrangements. Each graph holds
the position of the suggested value fixed. Returns the sharp edge ceilings
as a separate, *infeasible in general* diagnostic, not a joint policy.
"""

from itertools import combinations

import numpy as np

from . import correction_graph as cg

LIMIT = 0.01
METHODS = ("read", "project", "bounded", "focus", "focus_bounded")


def extension(c, pairs):
    """Maximum edge additions to nonnegative symmetric C with rho <= 1.

    For these cycles use adjugates to avoid subtracting nearly equal values
    when the original kernel is nearly reversible. I - C = A A^T for the
    incidence matrix A with entries signed square roots of transitions.
    """
    n = len(c)
    assert n == len(pairs)  # cycle
    a = np.zeros((n, n))
    for k, (u, v) in enumerate(pairs):
        a[u, k], a[v, k] = np.sqrt(c[u, v]), -np.sqrt(c[v, u])
    s = np.sqrt(c * c.T)
    assert np.allclose(a @ a.T, np.eye(n) - s, rtol=0, atol=2.0e-13)
    # adj(F) = adj(A)^T adj(A), F = A A^T. Each minor of A
    # here is a weighted sum on a path with a deleted vertex.
    take = np.array([np.delete(np.arange(n), j) for j in range(n)])
    minors = a[take[:, None, :, None], take[None, :, None, :]]
    cof = np.linalg.det(minors) * (-1.0) ** (np.arange(n)[:, None] + np.arange(n))
    adj = cof @ cof.T
    det = np.linalg.det(a) ** 2
    u, v = np.transpose(pairs)
    denominator = adj[u, v] + np.sqrt(adj[u, u] * adj[v, v])
    assert (denominator > 0).all()
    increase = det / denominator
    return increase


def point(s, axis, change):
    q = s.copy()
    u, v = axis
    q[u, v] += change
    q[v, u] += change
    eigen, vectors = np.linalg.eigh(q)
    assert abs(eigen[-1] - 1.0) < 2.0e-12 and eigen[-1] > eigen[-2]
    z = vectors[:, -1] * np.sign(vectors[0, -1])
    assert z.min() > 0.0
    r = q * z[None, :] / z[:, None]
    assert np.max(abs(1.0 - r.sum(axis=1))) < 1.0e-7
    r /= r.sum(axis=1)[:, None]
    assert np.max(abs(r * r.T - q**2)) < 1.0e-8
    return r


def bound(p, q, mass, limit=LIMIT):
    loss = np.max(mass[:, None] * (p - q))
    mix = min(1.0, limit / loss) if loss > 0 else 1.0
    r = p + mix * (q - p)
    assert np.max(mass[:, None] * (p - r)) <= limit + 1.0e-12
    return r


def all_edges(p):
    """Focus and two bounded rules. Last output is a per-edge oracle bound."""
    m, n = p.shape
    base = np.repeat(p[:, None, :], n, axis=1)
    out = {k: base.copy() for k in METHODS}
    frontier = {j: [] for j in range(n)}
    for i in range(n):
        triples = list(cg.edges(i))
        pairs = [(u, v) for u, v, _ in triples]
        u, v, j = np.array(triples).T
        mass = p.sum(1) - p[:, i]
        a = np.zeros((m, m))
        a[u, v] = p[u, j] / mass[u]
        a[v, u] = p[v, j] / mass[v]
        assert np.max(abs(a.sum(1) - 1.0)) < 2.0e-12
        s = np.sqrt(a * a.T)
        step = extension(a, pairs)
        # Constant multiplier uses the two possible confirmations and the
        # two refusal masses. All six values of j are considered symmetrically.
        factor = p[u, j] * p[v, j] * mass[u] * mass[v]
        gain = factor * (2.0 * s[u, v] + step) * step
        which = int(np.argmax(gain))
        focus = point(s, pairs[which], step[which])
        projected, _ = cg.projection(a)
        candidates = dict(
            project=projected, focus=focus, bounded=bound(a, projected, mass), focus_bounded=bound(a, focus, mass)
        )
        for k, y in candidates.items():
            change = factor * (y[u, v] * y[v, u] - a[u, v] * a[v, u])
            assert np.min(change) > -1.0e-9 and np.max(change - gain) < 1.0e-9
            if k == "focus":
                assert abs(change[which] - gain[which]) < 1.0e-9
                assert np.max(abs(np.delete(change, which))) < 1.0e-9
            out[k][u, i, j] = y[u, v] * mass[u]
            out[k][v, i, j] = y[v, u] * mass[v]
        for k, add in zip(j, gain, strict=True):
            frontier[k].append(float(add))
    for k, tab in out.items():
        assert np.array_equal(base.diagonal(axis1=1, axis2=2), tab.diagonal(axis1=1, axis2=2))
        assert np.max(abs(tab.sum(axis=2) - 1.0)) < 1.0e-9
        assert (tab > 0.0).all()
        if k.endswith("bounded"):
            assert np.min(tab - base) > -LIMIT - 1.0e-10
    return out, np.asarray([frontier[k] for k in range(n)])


def verify():
    """Compare all sharp bounds to direct spectral bisection on random cases."""
    rng = np.random.default_rng(2820)
    m = len(cg.PERMS)
    count = 0
    for scale in (0.0, 0.5, 3.0, 12.0):
        for _ in range(25):
            p = cg.probabilities(rng.normal(0, scale, (m, 3)))
            policies, bounds = all_edges(p)
            original = cg.adjusted(p)[0]
            for name in ("read", "project"):
                assert np.max(abs(policies[name] - original[name])) < 1.0e-10
            for j in range(3):
                values = {k: cg.outcomes(t, j)[:, 0] for k, t in policies.items()}
                for a, b in combinations(METHODS, 2):
                    assert np.all(abs(values[a] - values[b]) <= bounds[j] + 1.0e-9)
            for i in range(3):
                a = np.zeros((m, m))
                pairs = []
                for u, v, j in cg.edges(i):
                    a[u, v] = p[u, j] / (1 - p[u, i])
                    a[v, u] = p[v, j] / (1 - p[v, i])
                    pairs.append((u, v))
                a /= a.sum(axis=1, keepdims=True)
                s = np.sqrt(a * a.T)
                accept = extension(a, pairs)
                v = np.repeat(s[None, :, :], m, axis=0)
                k = np.arange(m)
                left, right = np.array(pairs).T
                lo, hi = np.zeros(m), np.ones(m)
                for _ in range(42):
                    mid = (lo + hi) / 2
                    v[k, left, right] = v[k, right, left] = s[left, right] + mid
                    valid = np.linalg.eigvalsh(v)[:, -1] <= 1.0
                    lo, hi = np.where(valid, mid, lo), np.where(valid, hi, mid)
                # In nearly reducible cases the eigenvalue changes slowly.
                assert np.max(abs(accept - mid)) < 1.0e-7
                count += m
    print("Verified", count, "edge maxima by direct spectral bisection.")


if __name__ == "__main__":
    verify()
