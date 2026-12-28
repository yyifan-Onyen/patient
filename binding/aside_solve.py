"""Global matching from queries in both directions, on one public input.

No answer, template type, companion input or row ID is available here.
Coordinates are (record, sorted role, first-mention value) once the
surface permutations have been undone. Thus ties can use a fixed order.
"""

from itertools import product

import numpy as np

from .aside import PERMS, Reading, content

P = np.asarray(PERMS, dtype=int)
BOTH = np.asarray([v for v in product(PERMS, repeat=2) if sum(i != j for i, j in zip(*v, strict=True)) == 2])
assert BOTH.shape == (18, 2, 3)
IDENTITY = np.eye(3)
A = IDENTITY[BOTH].reshape(18, -1)
B = IDENTITY[P].reshape(6, -1)
PRIMARY = "linked"
RAW = ("forward", "backward", "two", "separate", "together", "direct", "inverse")
ORDER = ("order", "nearest", "links")
COHERENT = (
    "normalized",
    "canonical",
    "vote",
    "worst",
    "margin",
    "posterior",
    "rows",
    "columns",
    "unlinked",
    "pooled",
    "roles",
    "values",
    PRIMARY,
)
MODELS = RAW + ORDER + COHERENT
# Raw models use only one of the six lexical renderings for each prediction.
COMPARISONS = (
    "normalized",
    "columns",
    "backward",
    "posterior",
    "order",
    "links",
    "forward",
    "two",
    "together",
    "canonical",
    "vote",
    "rows",
    "unlinked",
    "roles",
    "values",
    "pooled",
)


def center(x):
    return x - x.mean(axis=-1, keepdims=True) - x.mean(axis=-2, keepdims=True) + x.mean(axis=(-1, -2), keepdims=True)


def norm(x):
    # A direction with no information contributes zero.
    y = center(x)
    return y / np.maximum(1e-9, np.sqrt((y * y).sum(axis=(-1, -2), keepdims=True)))


def normalize(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def total(x):
    return x.reshape((*x.shape[:-3], 18)) @ A.T


def assignment(x):
    return BOTH[total(x).argmax(axis=-1)]


def separate(x):
    return P[(x.reshape((*x.shape[:-2], 9)) @ B.T).argmax(axis=-1)]


def row_rule(x):
    return x.argmax(axis=-1)


def align(x):
    # Scores supplied in alphabetical order of the surface words.
    assert x.shape == (6, 2, 3, 3)
    return np.take_along_axis(x, P[:, None, None, :], axis=-1)


def reader(v, x):
    assert isinstance(v, Reading)
    scores = np.asarray(x, dtype=np.float64)
    assert scores.shape == (6, 2, 2, 3, 3) and (scores <= 0).all() and np.isfinite(scores).all()
    d = align(scores[:, 0])
    e = align(scores[:, 1].swapaxes(-1, -2))
    # A complete matching uses every output word once. Adding a constant
    # to a row or column cannot change which matching wins.
    joint = d + e
    scale = norm(d) + norm(e)
    c = scale.mean(axis=0)
    naive = joint.mean(axis=0)
    fwd = d.mean(axis=0)
    rev = e.mean(axis=0)
    gain = total(joint)
    vote = np.bincount(gain.argmax(axis=-1), minlength=len(A))
    regret = gain.max(axis=-1, keepdims=True) - gain
    # One-vs-rest margin against the best different assignment.
    gaps = np.sort(gain, axis=-1)[:, -1] - np.sort(gain, axis=-1)[:, -2]
    weights = np.bincount(gain.argmax(-1), weights=gaps, minlength=len(A))
    out = {
        "forward": row_rule(d),
        "backward": row_rule(e),
        "two": row_rule(joint),
        "separate": separate(joint),
        "together": assignment(joint),
        "direct": assignment(d),
        "inverse": assignment(e),
        "canonical": assignment(joint[0]),
        "vote": BOTH[vote.argmax()],
        "margin": BOTH[weights.argmax()],
        "worst": BOTH[regret.max(axis=0).argmin()],
        "posterior": BOTH[normalize(gain).sum(axis=0).argmax()],
        "rows": row_rule(naive),
        "columns": row_rule(c),
        "unlinked": separate(naive),
        "roles": assignment(fwd),
        "values": assignment(rev),
        "pooled": assignment(naive),
        "normalized": separate(c),
        "linked": assignment(c),
    }
    out.update(order_only(v))
    assert set(out) == set(MODELS)
    proposals = []
    for name in MODELS:
        z = np.asarray(out[name])
        if name not in RAW:
            assert z.shape == (2, 3)
            z = np.broadcast_to(z, (6, 2, 3))
        assert z.shape == (6, 2, 3) and np.isin(z, (0, 1, 2)).all()
        proposals.append(z)
    return np.stack(proposals)


def order_only(v):
    roles = [s.lower() for s in v.roles]
    words = v.canonical()
    trace = []
    for note in v.notes:
        items = content(note, v)
        r = np.array([items.index(s) for s in roles])
        w = np.array([items.index(s) for s in words])
        trace.append((r, w))
    dist = np.asarray([-abs(r[:, None] - w[None, :]) for r, w in trace], dtype=float)
    return {
        "order": np.asarray([w.argsort()[r.argsort().argsort()] for r, w in trace]),
        "nearest": separate(dist),
        "links": assignment(dist),
    }


def checks():
    rng = np.random.default_rng(1591)
    x = rng.normal(size=(60, 2, 3, 3))
    brute = np.asarray(
        [[sum(k[doc, r, w] for doc, u in enumerate(y) for r, w in enumerate(u)) for y in BOTH] for k in x]
    )
    np.testing.assert_allclose(total(x), brute, atol=1.0e-12)
    assert np.array_equal(assignment(x), BOTH[brute.argmax(axis=1)])
    for i in range(len(BOTH)):
        assert np.array_equal(assignment(IDENTITY[BOTH[i]]), BOTH[i])
    nuisance = rng.normal(size=(60, 2, 1, 3)) + rng.normal(size=(60, 2, 3, 1))
    np.testing.assert_allclose(center(x), center(x + nuisance), atol=1.0e-12)
    np.testing.assert_allclose(norm(x), norm(4 * x + nuisance), atol=1.0e-12)
    assert np.array_equal(assignment(x), assignment(x + nuisance))
    assert np.array_equal(separate(x), separate(x + nuisance))
    assert np.array_equal(assignment(center(x)), assignment(x))
    assert np.array_equal(assignment(np.zeros((2, 3, 3))), BOTH[0])
    assert not norm(np.ones((2, 3, 3))).any()
    probe = np.arange(6 * 2 * 3 * 3).reshape(6, 2, 3, 3)
    for i, p in enumerate(PERMS):
        assert np.array_equal(align(probe)[i], probe[i][:, :, p])
    print("Exhaustive matching and invariance tests", len(brute), len(BOTH), len(MODELS))


if __name__ == "__main__":
    checks()
