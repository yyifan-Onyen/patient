"""Shrinkage for answer grids with missing sources.

Two sources can convey nearly the same evidence. A conditional table
over their joint pattern does not double-count duplicates. For rare or
unseen patterns, smooth toward estimates ignoring one source at a time.
Use training strata to infer a reporting regime. Predictions receive
only the grid. A single entry never identifies the subject.
"""

from itertools import product
from time import monotonic

import numpy as np
from scipy.special import logsumexp, softmax

from . import multi_kernel as k
from . import multi_source as d


def mass(x):
    return x / x.sum(-1, keepdims=True)


def agree_counts(x, target, u):
    """Counts for every subset of possibly informative entries."""
    assert x.shape[1] == u.shape[1] and x.shape[1] <= 6
    pool = {}
    mask = np.array([j for j, col in enumerate(x.T) if len(set(col)) > 1], int)
    n = 2 ** len(mask)
    base = np.concatenate([x[:, mask], u[:, mask]]).astype("int64") + 2
    assert base.min(initial=0) >= 0 and base.max(initial=0) < 6
    codes = base * (6 ** np.arange(len(mask)))
    src = target.reshape(len(target), -1)
    for subset in sorted(range(n), key=lambda b: b.bit_count()):
        used = np.flatnonzero((subset >> np.arange(len(mask))) & 1)
        _, inv = np.unique(codes[:, used].sum(1), return_inverse=True)
        found = np.zeros((int(inv.max()) + 1, src.shape[1]))
        np.add.at(found, inv[: len(x)], src)
        parents = tuple(subset - (1 << int(i)) for i in used)
        observed = found[inv[len(x) :]].reshape(len(u), *target.shape[1:])
        pool[subset] = observed, parents
    return pool


def backoff(table, smooth, prior=0.5):
    """A mixture of all leave-one-channel-out distributions."""
    stage = {}
    for idx, (count, parents) in table.items():
        if not parents:
            prev = np.zeros_like(count) + float(prior)
        else:
            prev = sum(stage[p] for p in parents) * (smooth / len(parents))
        stage[idx] = mass(count + prev)
    return stage[len(table) - 1]


def stratified(x, y, z, u):
    """A stack of partial-pooling conditional models with separate gates."""
    hi = k.labels(y)
    strata = np.eye(3)[z]
    out = {}
    gates = {a: k.type_posterior(x, z, u, rate=a, exclude="none") for a in (0.12, 0.5)}
    for j in range(d.NQ):
        targets = hi[:, j, : d.WIDTHS[j]]
        classes = strata[:, :, None] * targets[:, None, :]
        data = np.concatenate([targets[:, None, :], classes], 1)
        table = agree_counts(x[:, j], data, u[:, j])
        for strength in (1.0, 5.0, 16.0, 50.0):
            a = backoff(table, strength)
            generic = a[:, 0]
            conditional = a[:, 1:]
            for gweight in (0.12, 0.5):
                gate = gates[gweight][:, j]
                mixture = (gate[:, :, None] * conditional).sum(1)
                for h in (0.0, 0.4, 0.95):
                    if h == 0 and gweight != 0.12:
                        continue
                    loc = f"subsets/{strength}/{gweight}/{h}"
                    probs = out.setdefault(loc, np.zeros((len(u), d.NQ, k.KMAX)))
                    probs[:, j, : d.WIDTHS[j]] = (1 - h) * generic + h * mixture
    return out


def likelihood(x, y, z, u, shrink=8.0, alpha=0.5):
    """Condition on regime and response with shrinkage toward the pooled channel."""
    # n[q,h,t,s,v] records the number of accounts in training stratum
    # h with target t and source s voting v for the current question q.
    source = k.support(x)
    cls = k.labels(y)
    group = np.eye(3)[z]
    n = np.einsum("ih,iqt,iqsv->qhtsv", group, cls, source, optimize=True)
    pool = n.sum(axis=1, keepdims=True)
    counts = np.einsum("ih,iqt->qht", group, cls)
    lhs = mass(pool + alpha)
    # Source-level prior allows truly rare reports and new missingness.
    cond = mass(n + shrink * lhs)
    prior_y = counts + alpha
    prior_y = np.where(k.MASK[:, None, :], prior_y, 0.0)
    prior_y = mass(prior_y)
    prior = np.log(prior_y, where=prior_y > 0, out=np.full_like(prior_y, -np.inf))
    xlog = np.einsum("iqsv,qhtsv->iqht", k.support(u), np.log(cond), optimize=True)
    return xlog, prior


def marginalize(x, y, z, u):
    out = {}
    for h in (1.0, 8.0, 32.0):
        xl, prior = likelihood(x, y, z, u, h)
        for temperature in (0.55, 0.9, 1.4):
            joint = prior + temperature * xl
            evidence = logsumexp(joint, axis=-1).sum(axis=1)
            probs = softmax(joint, axis=-1)
            for density in (0.1, 0.5):
                gate = softmax(evidence * density, axis=-1)
                out[f"conditional/{h}/{temperature}/{density}"] = np.einsum("ih,iqht->iqt", gate, probs)
    return out


def hold_out(seed):
    x, y, z = k.training(seed)
    u, v = d.public(seed, "dev")
    result = stratified(x, y, z, u) | marginalize(x, y, z, u)
    for prob in result.values():
        np.testing.assert_allclose(prob.sum(2), 1.0, rtol=1e-8)
    return result, v


def compare():
    start = monotonic()
    records = []
    for seed in d.SEEDS:
        records.append(hold_out(seed))
        print(seed, round(monotonic() - start, 2), flush=True)
    scores = {k: np.concatenate([r[k] for r, y in records]) for k in records[0][0]}
    y = np.concatenate([y for r, y in records])
    for first, second in product(
        ("subsets/5.0/0.5/0.4", "subsets/16.0/0.5/0.4", "subsets/5.0/0.12/0.0"),
        ("conditional/8.0/0.9/0.5", "conditional/32.0/0.55/0.1"),
    ):
        scores[f"both/{first}/{second}"] = (scores[first] + scores[second]) / 2
    for key, p in scores.items():
        a = p.argmax(2) == y
        print(
            key,
            round(100 * a.mean(), 3),
            round(((p - k.labels(y)) ** 2).sum(2).mean(), 4),
            np.round(100 * a.mean(0)).astype(int).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    compare()
