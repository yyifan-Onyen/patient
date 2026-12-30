"""Predictive boundary for the study over 18 questions.

Only the 216 training records provide fitted targets. No procedure here
accepts a path, ID, difficulty field of a new memory, or split specifier.
The diary reader gets just the anonymous English render and the 18 tasks.
"""

import numpy as np

from . import multi_axis as ma
from . import multi_daily as md
from . import multi_kernel as mk
from . import multi_occurrence as mo
from . import multi_source as d

SHIFTS = tuple(range(101, 133))
MARGINAL = "totals"
PRIMARY = "linked"
ATOMS = "answer-grid"


def random_maps():
    return [f"shuffle-{j}" for j in SHIFTS]


def diary_sets(rows, kind):
    if kind in (PRIMARY, MARGINAL):
        ix = 0
    else:
        assert kind in random_maps()
        ix = int(kind.split("-")[-1])
    original = mo.bundle(rows, 0, True)
    if not ix:
        return original
    alternate = mo.bundle(rows, ix, True)
    for q in d.QUESTIONS:
        # Preserve exactly the same features for the marginal model.
        # Reuse those floats after checking for round-off in sums.
        for level in (0, 1):
            for x, y in zip(original.table[q][level], alternate.table[q][level], strict=True):
                np.testing.assert_allclose(x, y, rtol=1.0e-9, atol=1.0e-9, err_msg=q)
            alternate.table[q][level] = original.table[q][level]
    return alternate


def from_diaries(train, y, queries, kind):
    first, second = diary_sets(train, kind), diary_sets(queries, kind)
    x, u = md.tables(first, second, kind != MARGINAL)
    g, h = md.basis(x, u)
    nominal = md.scores(y, md.combine(g, "mixed"), md.combine(h, "mixed"), "logit", 1.0)
    linear = md.scores(y, md.combine(g, "linear"), md.combine(h, "linear"), "logit", 0.3)
    ordered = ma.update(x, y, u, nominal, 1.0)
    p = (nominal + linear + ordered) / 3
    return p, dict(nominal=nominal, linear=linear, ordered=ordered)


def from_atoms(x, y, z, u):
    recipe = next(v for v in mk.RECIPES if v.name == "subject")
    return mk.predict(x, y, z, u, recipes=[recipe])["logit/subject"]


def margin(p):
    assert p.ndim == 3 and p.shape[1:] == mk.MASK.shape
    np.testing.assert_allclose(p.sum(-1), 1.0, rtol=1.0e-8)
    assert np.all(p >= 0) and np.all(p[:, ~mk.MASK] == 0.0)
    ordered = np.sort(p, axis=-1)
    return ordered[:, :, -1] - ordered[:, :, -2]


def eligible(p, atoms):
    if atoms is None:
        return np.ones(p.shape[:2], bool)
    return (atoms != d.MISSING).sum(-1) >= 2


def accept(p, threshold, atoms=None):
    return (~eligible(p, atoms)) | (margin(p) >= threshold)


def calibrate(p, y, atoms=None):
    """Match the authors' 101-point micro F0.5 margin search."""
    assert len(y) == len(p) == d.SPLITS["calibration"]
    z = margin(p)
    considered = eligible(p, atoms)
    hit = p.argmax(-1) == y
    top = -1.0
    for j in range(101):
        theta = j * 0.01
        keep = (~considered) | (z >= theta)
        tp = int((keep & hit).sum())
        fp = int((keep & (~hit)).sum())
        fn = int((~keep).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        denom = 0.25 * precision + recall
        f = 1.25 * precision * recall / denom if denom else 0.0
        if f > top:
            best = theta
            top = f
    return float(best)
