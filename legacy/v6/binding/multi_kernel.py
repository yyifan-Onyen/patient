"""Conditional estimators for conflicting categorical reports on a single account.

Learn four models from the same training grid. Features can include the five
reports for this question, higher order agreements, a summary of other topics,
or the other reports on this topic. No one needs to know the class of a new
account. The three-way nuisance type is supervised on training data only.
"""

import argparse
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from . import multi_source as d

TOPIC = tuple(d.sx.QUESTIONS[q]["topic"] for q in d.QUESTIONS)
NEIGHBORS = np.asarray([[i != j and t == v for i, t in enumerate(TOPIC)] for j, v in enumerate(TOPIC)], float)
REMOTE = np.asarray([[t != v for t in TOPIC] for v in TOPIC], float)
OTHER = 1.0 - np.eye(d.NQ)
KMAX = max(d.WIDTHS)
MASK = np.arange(KMAX)[None, :] < np.asarray(d.WIDTHS)[:, None]
STRATA = ("stable", "stated_vs_revealed", "temporal_shift")


def training(seed):
    x, y = d.public(seed, "train")
    index = d.resources().training_metadata[seed]
    z = np.asarray([STRATA.index(index[person]) for person in d.resources().ids["train"]])
    assert tuple(np.bincount(z)) == (72, 72, 72)
    return x, y, z


def normalize(logits):
    assert logits.shape[-2:] == MASK.shape
    return softmax(np.where(MASK, logits, -np.inf), axis=-1)


def support(x):
    """The extra two values are unreported or outside the vocabulary."""
    assert x.shape[1:] == (d.NQ, d.NS) and x.min() >= -2 and x.max() < KMAX
    return np.eye(KMAX + 2)[x + 2]


def type_posterior(x, z, u, rate=0.2, exclude="same"):
    """Per-question probability of each reporting regime given indirect observations."""
    pools = np.eye(3)[z]
    counts = np.einsum("ip,iqsv->pqsv", pools, support(x))
    tables = np.log((counts + 0.5) / (counts.sum(-1, keepdims=True) + 0.5 * counts.shape[-1]))
    # For "same" drop the entire target topic. "query" drops the row alone.
    evidence = np.einsum("pqsv,iqsv->iqp", tables, support(u))
    mask = {"same": REMOTE, "query": OTHER, "none": np.ones_like(OTHER)}[exclude]
    likelihood = np.einsum("ij,njp->nip", mask, evidence)
    return softmax(np.log(1 + pools.sum(0)) + rate * likelihood, axis=-1)


def labels(y):
    return np.eye(KMAX)[y]


def onehot(z):
    return np.repeat(np.eye(3)[z][:, None], d.NQ, axis=1)


def encoded(x):
    return ((x + 2) * (KMAX + 2) ** np.arange(d.NS)).sum(-1)


def features(x, z, generic=False):
    basic = support(x).reshape(len(x), d.NQ, -1)
    if generic:
        descriptor = (x[:, :, :, None] == x[:, :, None, :]) & (x[:, :, :, None] >= 0)
        basic = np.concatenate([basic, descriptor.reshape(len(x), d.NQ, -1)], axis=-1)
    seen = np.ones((len(x), d.NQ, 1))
    return np.concatenate([seen, basic], axis=-1), z


def grams(x, t, u, r):
    primary, g = features(x, t)
    alt, h = features(u, r)
    simple = np.einsum("iqk,jqk->qij", alt, primary)
    signature = (encoded(u).T[:, :, None] == encoded(x).T[:, None, :]).astype(float)
    regime = np.einsum("iqk,jqk->qij", h, g)
    if x is u and t is r:
        signature = np.ascontiguousarray(signature)

    def links(weights):
        c = weights / weights.sum(1, keepdims=True)
        return (c @ simple.reshape(d.NQ, -1)).reshape(simple.shape)

    return np.stack([simple, signature, regime, links(NEIGHBORS), links(REMOTE)])


@dataclass(frozen=True)
class Recipe:
    name: str
    pair: float = 0.0
    regime: float = 0.0
    change: float = 0.0
    topic: float = 0.0
    all_topics: float = 0.0
    ridge: float = 1.0

    def kernel(self, g):
        base, match, t, near, far = g
        return (
            base
            + match * self.pair
            + t * self.regime
            + t * base * self.change
            + near * self.topic
            + far * self.all_topics
        )


RECIPES = (
    Recipe("reports"),
    Recipe("pattern", pair=1.0),
    Recipe("subject", regime=1.0),
    Recipe("interact", regime=1.0, change=0.6),
    Recipe("subject-pattern", pair=1.0, regime=1.0, change=0.5),
    Recipe("near", topic=0.4),
    Recipe("context", all_topics=1.0),
    Recipe("same", pair=0.5, regime=1.0, change=0.5, topic=0.4),
    Recipe("wide", pair=0.5, regime=1.0, change=0.5, topic=0.4, all_topics=0.4),
    Recipe("topic", regime=1.0, change=0.5, topic=1.0),
)
assert len(set(z.name for z in RECIPES)) == len(RECIPES)


def kernel_ridge(y, gram, reg):
    hi = labels(y).transpose(1, 0, 2)
    diag = np.eye(gram.shape[-1])
    w = np.linalg.solve(gram + reg * diag, hi)
    assert np.abs((gram + reg * diag) @ w - hi).max() < 1e-7
    return w


def brier_projection(raw):
    """Euclidean projection onto a simplex with a row-specific class set."""
    q = np.where(MASK, raw, -1e8)
    rank = np.sort(q, axis=-1)[..., ::-1]
    offset = (np.cumsum(rank, axis=-1) - 1.0) / np.arange(1, rank.shape[-1] + 1)
    cutoff = np.max(offset, axis=-1, keepdims=True)
    p = np.maximum(0, q - cutoff)
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-7)
    return p


def kernel_logit(y, k, reg):
    """Optimize in the empirical feature space after an exact eigendecomposition."""
    yhot = labels(y)
    assert k.shape == (d.NQ, len(y), len(y))
    values, vectors = np.linalg.eigh(k)
    assert values.min() > -1e-7
    use = values > 1e-8
    cols = int(use.sum(-1).max())
    lvals = np.where(use, np.sqrt(np.maximum(values, 0.0)), 0.0)[:, -cols:]
    u = vectors[:, :, -cols:]
    h = u * lvals[:, None, :]

    def obj(flat):
        w = flat.reshape(d.NQ, cols, KMAX)
        out = (h @ w).transpose(1, 0, 2)
        logz = logsumexp(np.where(MASK, out, -np.inf), axis=-1)
        resid = normalize(out) - yhot
        value = logz.sum() - (out * yhot).sum() + reg * 0.5 * (flat @ flat)
        grad = h.transpose(0, 2, 1) @ resid.transpose(1, 0, 2) + reg * w
        return value, grad.ravel()

    res = minimize(
        obj,
        np.zeros(d.NQ * cols * KMAX),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=1000, ftol=1.0e-13, gtol=1.0e-6, maxcor=12),
    )
    assert res.success and abs(res.jac).max() < 0.01, (res.message, res.nit, abs(res.jac).max())
    inverse = np.divide(1.0, lvals, where=lvals > 0, out=np.zeros_like(lvals))
    return (u * inverse[:, None, :]) @ res.x.reshape(d.NQ, cols, KMAX)


def predict(x, y, z, u, recipes=RECIPES, types=True, link="same", scale=0.2):
    t = onehot(z) if types else np.zeros((len(x), d.NQ, 3))
    r = type_posterior(x, z, u, scale, link) if types else np.zeros((len(u), d.NQ, 3))
    train = grams(x, t, x, t)
    target = grams(x, t, u, r)
    result = {}
    for cfg in recipes:
        k = cfg.kernel(train)
        a = cfg.kernel(target)
        for loss, reg, fit, transform in (
            ("square", cfg.ridge * 3, kernel_ridge, brier_projection),
            ("logit", cfg.ridge, kernel_logit, normalize),
        ):
            coeff = fit(y, k, reg)
            scores = (a @ coeff).transpose(1, 0, 2)
            result[f"{loss}/{cfg.name}"] = transform(scores)
    return result


def development(seeds):
    outcomes = []
    labels = []
    for i in seeds:
        x, y, z = training(i)
        u, v = d.public(i, "dev")
        probs = predict(x, y, z, u)
        print(i, round(100 * np.mean(probs["logit/same"].argmax(2) == v), 2), flush=True)
        outcomes.append(probs)
        labels.append(v)
    truth = np.concatenate(labels)
    for key in outcomes[0]:
        p = np.concatenate([o[key] for o in outcomes])
        wins = np.mean(p.argmax(2) == truth, axis=1)
        print(
            key,
            round(100 * wins.mean(), 2),
            [round(100 * float(g.mean()), 1) for g in np.array_split(wins, len(seeds))],
            round(np.mean(np.sum((p - np.eye(KMAX)[truth]) ** 2, axis=2)), 4),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", default=list(d.SEEDS), choices=d.SEEDS)
    a = parser.parse_args()
    development(a.seeds)
