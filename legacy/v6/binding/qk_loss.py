"""A shared linear word scorer. Only direct survey rewards supply supervision.

A comparison group pools logit gaps from one or more histories around the
fixed option of no mistakes. Its convex loss divided by log(2) upper bounds
the indicator of any argmax error, including ties. Shuffling groups changes
only the denominators of this loss. The candidate words of another history
never enter an individual prediction.
"""

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .assessment import TRIALS
from .freeze import hashof
from .propagate import collect
from .sample import seed

METHODS = ("individual", "shuffle", "linked")
VIEWS = ("plain", "rotary", "neutral", "difference", "change", "stack")
REG = 0.1


@dataclass(frozen=True)
class Evidence:
    ids: np.ndarray
    targets: np.ndarray
    pairs: list
    single: list
    metadata: dict


def certified(b, trial, docs):
    """Indices only for positive evidence. Do not infer labels from another history."""
    assert trial in TRIALS and len(docs) == 512
    prompts, winners, src = collect(b, trial)
    facts = {}
    for q, label in winners.items():
        key = q.life, q.style, q.history, q.query
        assert facts.setdefault(key, label) == label
    targets = {}
    for i, x in enumerate(docs):
        key = x.life, x.style, x.history, x.query
        assert {(q.life, q.style, q.history, q.query) for q in prompts[i * 2 : i * 2 + 2]} == {key}
        if key in facts:
            targets[i] = x.candidates().index(facts[key])
    assert len(targets) == len(facts)
    pairs, single = [], []
    for j in range(0, len(docs), 2):
        good = [i for i in (j, j + 1) if i in targets]
        if len(good) == 2:
            a, z = [docs[i] for i in good]
            assert set(a.candidates()) == set(z.candidates())
            assert a.query == z.query and a.history != z.history
            pairs.append(good)
        elif good:
            single.append(good)
    ids = np.array(list(targets))
    tags = dict(source=src, used=len(ids), labels=hashof(sorted(targets.items())), pairs=len(pairs), single=len(single))
    return Evidence(ids, np.array(list(targets.values())), pairs, single, tags)


def grouping(ev, lengths, method, trial):
    """Match by number of admissible errors. Keep singleton histories in every arm."""
    assert method in METHODS
    if method == "individual":
        groups = [[int(i)] for i in ev.ids]
    else:
        groups = [x[:] for x in ev.single]
        pools = defaultdict(list)
        for i, j in ev.pairs:
            assert lengths[i] == lengths[j]
            pools[int(lengths[i])].append((i, j))
        rng = np.random.default_rng(seed("probe-links", trial))
        for n, pool in sorted(pools.items()):
            pairs = [pool[i] for i in rng.permutation(len(pool))]
            a, b = zip(*pairs, strict=True)
            if method == "shuffle":
                assert len(b) > 1, (n, len(b))
                b = b[1:] + b[:1]
                assert all(i // 2 != j // 2 for i, j in zip(a, b, strict=True))
            groups += list(zip(a, b, strict=True))
    mapping = {i: g for g, group in enumerate(groups) for i in group}
    assert sorted(mapping) == ev.ids.tolist() and sum(map(len, groups)) == len(ev.ids)
    return np.array([mapping[i] for i in ev.ids])


def view(x, form):
    """x: (words, actual/neutral, first/last/after, raw/rotary, layer, head)."""
    assert form in VIEWS and x.shape[1:] == (2, 3, 2, 36, 32)
    if form == "stack":
        return np.concatenate([view(x, k) for k in ("plain", "rotary", "difference", "change")], axis=1)
    rotary = int(form in ("rotary", "change"))
    index = int(form == "neutral")
    values = np.array(x[:, index, :, rotary], dtype=np.float32, order="C", copy=True)
    if form in ("difference", "change"):
        values -= x[:, 1, :, rotary]
    return values.reshape(len(values), -1)


def design(x, lengths, ev):
    start = np.cumsum(lengths) - lengths
    lengths = np.asarray(lengths)
    assert np.min(lengths) >= 2 and int(lengths.sum()) == len(x)
    positions = np.concatenate([np.arange(start[i], start[i] + lengths[i]) for i in ev.ids])
    answers = start[ev.ids] + ev.targets
    idx = np.repeat(np.arange(len(ev.ids)), lengths[ev.ids])
    assert np.all((ev.targets >= 0) & (ev.targets < lengths[ev.ids]))
    assert np.array_equal(positions[idx.searchsorted(np.arange(len(ev.ids))) + ev.targets], answers)
    mask = positions != answers[idx]
    which = idx[mask]
    margins = np.asarray(x[positions[mask]], dtype=np.float64) - x[answers[which]]
    scale = float(np.sqrt(np.einsum("ij,ij->", margins, margins) / len(margins)))
    assert scale > 0 and np.isfinite(scale)
    margins /= scale
    return margins, which, scale


def loss(w, x, owners, count, reg):
    scores = x @ w
    top = np.zeros(count)
    np.maximum.at(top, owners, scores)
    ex = np.exp(scores - top[owners])
    denom = np.exp(-top) + np.bincount(owners, weights=ex, minlength=count)
    vals = top + np.log(denom)
    mass = ex / denom[owners]
    return vals.sum() + 0.5 * reg * (w @ w), x.T @ mass + reg * w


def solve(des, groups, method, reg=REG):
    x, owners, scale = des
    group = groups[owners]
    assert np.array_equal(np.unique(group), np.arange(1 + max(group)))
    # Match the number of contributions near the high-confidence limit.
    fit = minimize(
        loss,
        np.zeros(x.shape[1]),
        args=(x, group, int(max(group)) + 1, reg),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1200, ftol=1e-11, gtol=1e-6, maxcor=24),
    )
    assert fit.success and np.max(abs(fit.jac)) < 0.005, (fit.message, fit.fun, fit.nit, np.max(abs(fit.jac)))
    w = fit.x / scale
    details = dict(
        method=method,
        loss=float(fit.fun),
        iterations=int(fit.nit),
        scale=scale,
        linf=float(np.max(abs(fit.jac))),
        l2=float(np.linalg.norm(fit.x)),
        reg=reg,
        groups=hashof(groups.tolist()),
        weights=hashof(w.tolist()),
    )
    return w, details


def top_head(x, lengths, ev):
    """One head and token location, maximizing training recovery with fixed tie order."""
    offsets = np.cumsum(lengths) - lengths
    wins = np.zeros(x.shape[1], dtype=int)
    for i, t in zip(ev.ids, ev.targets, strict=True):
        values = x[offsets[i] : offsets[i] + lengths[i]]
        wins += np.argmax(values, axis=0) == t
    best = int(np.argmax(wins))
    w = np.zeros(x.shape[1])
    w[best] = 1
    position, layer, head = np.unravel_index(best, (3, 36, 32))
    return w, dict(
        token=int(position),
        layer=int(layer),
        head=int(head),
        won=int(wins[best]),
        ties=int((wins == wins[best]).sum()),
        answers=len(ev.ids),
    )


def concordance(s):
    """Extrema over *all* perfect matchings of a common number of labelled histories.

    With s_i=log(sum_{word != target} exp(gap)), a pair costs log(1+exp(s_i)+exp(s_j)).
    Keep row order to calculate the measured matching. No held labels used to fit anything.
    """
    x = np.asarray(s, dtype=float).reshape(-1, 2)
    ordered = np.sort(x.ravel())

    def total(a, b):
        return float(np.logaddexp(0, np.logaddexp(a, b)).mean())

    first = total(ordered[::2], ordered[1::2])
    n = len(ordered) // 2
    last = total(ordered[:n], ordered[-1 : n - 1 : -1])
    observed = total(x[:, 0], x[:, 1])
    assert first - 1e-12 <= observed <= last + 1e-12
    return dict(
        minimum=first,
        maximum=last,
        linked=observed,
        near_min=float((last - observed) / (last - first)) if last > first + 1e-12 else None,
    )


def self_test():
    rng = np.random.default_rng(734163)

    # Brute-force every matching on eight vertices.
    def pairings(seq):
        if not seq:
            yield ()
            return
        for i in range(1, len(seq)):
            for tail in pairings(seq[1:i] + seq[i + 1 :]):
                yield (seq[0], seq[i], *tail)

    all_matches = list(pairings(list(range(8))))
    assert len(all_matches) == 105
    for _rep in range(40):
        z = rng.normal(size=8) * rng.uniform(0.5, 24)
        vals = [concordance(z[list(indices)]) for indices in all_matches]
        assert abs(min(q["linked"] for q in vals) - vals[0]["minimum"]) < 1e-11
        assert abs(max(q["linked"] for q in vals) - vals[0]["maximum"]) < 1e-11
    checks = 0
    for n, p in itertools.product([2, 5, 8], [3, 7]):
        weights = rng.normal(size=p)
        lengths = rng.integers(1, 10, size=n)
        x = rng.normal(size=(sum(lengths), p))
        for unit in [1, 2, 3]:
            ids = np.repeat(np.arange(n) // unit, lengths)
            count = int(max(ids)) + 1
            value, grad = loss(weights, x, ids, count, 0.2)
            actual = 0.1 * (weights @ weights)
            for g in range(count):
                response = x[ids == g] @ weights
                cost = np.log1p(np.exp(response).sum())
                assert cost >= math.log(2) * int(max(response) >= 0)
                actual += cost
            assert abs(value - actual) < 1e-10
            h = 1e-5
            fd = [
                (loss(weights + e * h, x, ids, count, 0.2)[0] - loss(weights - e * h, x, ids, count, 0.2)[0]) / (2 * h)
                for e in np.eye(p)
            ]
            assert np.allclose(fd, grad, rtol=2e-6, atol=2e-7)
            checks += p
    print("Verified", len(all_matches) * 40, "matching objectives and", checks, "derivative entries.")


if __name__ == "__main__":
    self_test()
