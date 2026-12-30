"""Global controls supplied with the local reader's observations and priors.

A kernel and a tree ensemble can inspect the original monthly features,
the mean and spread of the day-level features, and the four probabilities
obtained by propagating the fixed offsets. A residual model also starts
with those probabilities as base logits. All three receive the offset
information before training. No control uses fitted training probabilities
as features.
"""

import argparse
from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from . import dated_fit as fit
from . import dated_read as rd
from . import diary_forest as forest
from . import multi_daily as daily
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_source as data

LOCAL = {"B2": "exercise", "F2": "exercise", "C2": "social", "F1": "social"}


def control_set(pages, notes):
    """No fitted probabilities are needed, even for the three fallback items."""
    n = notes.size
    zeros = np.broadcast_to(mk.MASK / mk.MASK.sum(1, keepdims=True), (n, data.NQ, mk.KMAX)).copy()
    offsets = {
        "parameters": {name: [0.0] * sum(x.shape[-1] for _, x in getattr(notes, name).pilots) for name in rd.STEPS}
    }
    base, track = fit.apply(notes, offsets, zeros, collect=True)
    standard = model.diary_sets(pages, model.PRIMARY)
    rows = []
    for j, q in enumerate(data.QUESTIONS):
        old = standard.matrix(q, (0, 1, 2))
        if q in rd.UNCHANGED:
            rows.append(old)
            continue
        task = LOCAL.get(q, q)
        keys = [task]
        if q in ("E1", "G2", "D1"):
            keys.append("social")
        if q in ("E2", "G1"):
            keys.append("exercise")
        level = np.round(base[:, j], 10)
        columns = [old, level, np.log(level + 1.0e-6)]
        for key in keys:
            layer = getattr(notes, key)
            for (z, x), signal in zip(layer.pilots, track[key], strict=True):
                np.testing.assert_allclose(signal, expit(z), atol=1.0e-10)
                part = np.dstack([z, x, signal])
                if q in ("Ctrl1", "Ctrl2"):
                    part = part[:, -7:]
                elif q in ("C2", "C3"):
                    part = part[:, -14:]
                columns.extend([part.mean(1), part.std(1)])
                if q == "D1":
                    columns.append(part[:, 14:].mean(1) - part[:, :14].mean(1))
        rows.append(np.hstack(columns))
    assert all(np.isfinite(x).all() for x in rows)
    return rows, base


def residual(x, y, p, reg):
    """Nonlinear probe with a log offset, conditional on fixed probabilities."""
    mean = x.mean(0)
    scale = x.std(0)
    u = np.clip((x - mean) / scale, -4, 4) * np.sqrt(5 / len(scale))
    u = np.column_stack((u, np.ones(len(u))))
    k = p.shape[-1]
    h = np.eye(k)[y]
    offset = np.log(p + 1.0e-5)

    def objective(v):
        w = v.reshape(u.shape[1], k)
        logits = offset + u @ w
        value = logsumexp(logits, axis=-1).sum() - (h * logits).sum() + reg * 0.5 * (v @ v)
        grad = u.T @ (softmax(logits, axis=-1) - h) + reg * w
        return value, grad.ravel()

    result = minimize(
        objective,
        np.zeros(k * u.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1.0e-13, gtol=1.0e-6, maxiter=500),
    )
    assert result.success and abs(result.jac).max() < 0.001
    return mean, scale, result.x.reshape(u.shape[1], k)


def calibrate(trained, x, p):
    mean, scale, w = trained
    u = np.clip((x - mean) / scale, -4, 4) * np.sqrt(5 / len(scale))
    u = np.column_stack((u, np.ones(len(u))))
    return softmax(np.log(p + 1.0e-5) + u @ w, axis=-1)


@dataclass
class Controls:
    use: list
    train: list
    labels: np.ndarray
    trees: list
    adjustment: list

    def estimate(self, pages, notes, reference, supplied=None):
        cols, raw = control_set(pages, notes) if supplied is None else supplied
        u = [x[:, j] for x, j in zip(cols, self.use, strict=True)]
        g, h = daily.basis(self.train, u)
        coarse = daily.scores(self.labels, daily.combine(g), daily.combine(h), "logit", 1.0)
        trees = forest.apply(self.trees, u)
        no_update = raw.copy()
        adjusted = np.zeros_like(raw)
        for j, q in enumerate(data.QUESTIONS):
            k = data.WIDTHS[j]
            if q in rd.UNCHANGED and supplied is None:
                for p in (coarse, trees, no_update, adjusted):
                    p[:, j] = reference[:, j]
            else:
                adjusted[:, j, :k] = calibrate(self.adjustment[j], u[j], raw[:, j, :k])
        for p in (coarse, trees, no_update, adjusted):
            model.margin(p)
        return dict(kernel=coarse, trees=trees, offset=no_update, residual=adjusted)


def train(pages, notes, truth, trees=160, reg=1.0, supplied=None):
    cols, raw = control_set(pages, notes) if supplied is None else supplied
    use = [x.std(0) > 1.0e-7 for x in cols]
    x = [a[:, b] for a, b in zip(cols, use, strict=True)]
    post = []
    for j, q in enumerate(data.QUESTIONS):
        if q in rd.UNCHANGED and supplied is None:
            post.append(None)
        else:
            p = raw[:, j, : data.WIDTHS[j]]
            post.append(residual(x[j], truth[:, j], p, reg))
    return Controls(use, x, truth, forest.fit(x, truth, False, trees), post)


def dev(seed):
    start = monotonic()
    trainset, devset = [fit.pages(seed, q) for q in ("train", "dev")]
    labels, y = [data.public(seed, q)[1] for q in ("train", "dev")]
    a, b = rd.Notes(trainset), rd.Notes(devset)
    baseline = model.from_diaries(trainset, labels, devset, model.PRIMARY)[0]
    params = fit.fit(a, labels, 1.0)
    probs = fit.apply(b, params, baseline)
    fit.summary(seed, "open", "local", probs, y)
    m = train(trainset, a, labels)
    outs = m.estimate(devset, b, baseline)
    np.testing.assert_allclose(outs["offset"], fit.apply(b, params, baseline, "offset"))
    for arm, p in outs.items():
        fit.summary(seed, "open", arm, p, y)
        fit.summary(seed, "mixed", arm, (p + probs) / 2, y)
    print("seconds", round(monotonic() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev"])
    parser.add_argument("--seed", required=True, choices=data.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dev(args.seed)
