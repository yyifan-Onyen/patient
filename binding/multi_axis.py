"""Separate ordered outcomes from the event that a question does not apply.

An all-threshold proportional odds reader shares a direction across ordered
answers, using the official question schema. Unordered questions and the
total probability of edge options revert to the nominal output.
"""

import argparse
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import multi_daily as md
from . import multi_kernel as mk
from . import multi_occurrence as mo
from . import multi_source as m


def order(i):
    q = m.QUESTIONS[i]
    row = m.sx.QUESTIONS[q]
    enc = row.get("ordinal_encoding")
    if not enc:
        return []
    return [m.SPACES[i].index(z) for z in sorted(enc, key=enc.get)]


def ordered(train, y, query, penalty):
    """Predict P(y <= j | x), with a common slope across cut points."""
    edges = np.unique(y)
    assert len(edges) > 1
    flags = (y[:, None] <= edges[None, :-1]).astype(float)
    base = train.mean(0)
    scale = train.std(0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    x, t = [np.clip((v - base) / scale, -4, 4) * np.sqrt(5.0 / len(scale)) for v in (train, query)]
    edge_count = flags.shape[1]

    def objective(theta):
        b = theta[:edge_count]
        w = theta[edge_count:]
        z = b[None, :] + (x @ w)[:, None]
        loss = np.logaddexp(z, 0.0) - flags * z
        cost = loss.sum() + penalty * 0.5 * (w @ w)
        err = expit(z) - flags
        grad = np.hstack([err.sum(0), x.T @ err.sum(1) + penalty * w])
        return cost, grad

    res = minimize(
        objective,
        np.zeros(edge_count + x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=800, ftol=1e-14, gtol=1e-6),
    )
    assert res.success and np.max(np.abs(res.jac)) < 1.0e-3
    intercept = res.x[:edge_count]
    assert np.all(np.diff(intercept) > 0)
    val = expit(intercept[None, :] + (t @ res.x[edge_count:])[:, None])
    out = np.diff(np.column_stack([np.zeros(len(t)), val, np.ones(len(t))]), axis=-1)
    assert np.all(out >= 0)
    return edges, out


def update(x, y, u, nominal, penalty):
    pred = nominal.copy()
    for i, (a, b) in enumerate(zip(x, u, strict=True)):
        use = order(i)
        if len(use) < 2:
            continue
        valid = np.isin(y[:, i], use)
        if len(np.unique(y[valid, i])) < 2:
            continue
        sub, dist = ordered(a[valid], np.array([use.index(t) for t in y[valid, i]]), b, penalty)
        mass = nominal[:, i, use].sum(1)
        pred[:, i, use] = 0.0
        pred[:, i, np.asarray(use)[sub]] = dist * mass[:, None]
    np.testing.assert_allclose(pred.sum(-1), 1.0)
    return pred


def dev_model(s, mode):
    ix = 1 if mode == "shuffled" else 0
    a, b = [mo.bundle(md.cards(s, part), ix, True) for part in ("train", "dev")]
    x, u = md.tables(a, b, mode != "marginal")
    _, y = m.public(s, "train")
    _, v = m.public(s, "dev")
    g, h = md.basis(x, u)
    nominal = md.scores(y, md.combine(g, "mixed"), md.combine(h, "mixed"), "logit", 1.0)
    linear = md.scores(y, md.combine(g, "linear"), md.combine(h, "linear"), "logit", 0.3)
    out = dict(mixed=nominal, linear=linear)
    for reg in (0.1, 0.3, 1.0, 3.0):
        ord_pred = update(x, y, u, nominal, reg)
        out[f"ord-{reg}"] = ord_pred
        out[f"half-{reg}"] = (ord_pred + nominal) / 2
        out[f"third-{reg}"] = (ord_pred + nominal + linear) / 3
    return out, v


def run(mode):
    tic = monotonic()
    packs = []
    for s in m.SEEDS:
        packs.append(dev_model(s, mode))
        print(mode, s, round(monotonic() - tic, 1), flush=True)
    truth = np.concatenate([v for _, v in packs])
    for name in packs[0][0]:
        p = np.concatenate([d[name] for d, t in packs])
        hit = p.argmax(-1) == truth
        print(
            mode,
            name,
            round(100 * hit.mean(), 3),
            round(((p - mk.labels(truth)) ** 2).sum(-1).mean(), 4),
            np.round(100 * hit.mean(0)).astype(int).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("modes", nargs="+", choices=("aligned", "marginal", "shuffled"))
    for mode in a.parse_args().modes:
        run(mode)
