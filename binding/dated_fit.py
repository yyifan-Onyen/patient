"""Weak supervision by monthly answers; no daily labels or new generator data.

Local fits estimate correction terms around fixed offsets. Shared variables
flow forward (exercise into causes of missed workouts, for example). Apart
from the two explicitly shared fits we do not backpropagate later questions
into earlier ones. All training runs use the training partition of one edition.
"""

import argparse
from functools import lru_cache
from time import monotonic

import numpy as np
import torch
from scipy.optimize import minimize

from . import dated_read as rd
from . import dated_sum as sums
from . import multi_daily as daily
from . import multi_kernel as mk
from . import multi_model as model
from . import multi_source as data

OPTIONS = ("fitted", "daily-mode", "offset")
PENALTY = 3.0


def inputs(local):
    pilots = [(sums.tensor(z), sums.tensor(x)) for z, x in local.pilots]
    aux = [sums.tensor(u) for u in local.shared]
    return pilots, aux


def logits(pilots, coef):
    offsets = []
    pos = 0
    for z, x in pilots:
        n = x.shape[-1]
        offsets.append(torch.sigmoid(z + x @ coef[pos : pos + n]))
        pos += n
    assert len(coef) == pos
    return tuple(offsets)


def learn(name, pilots, aux, labels, penalty):
    n = sum(x.shape[-1] for _, x in pilots)
    start = np.zeros(n)
    truth = torch.tensor(labels, dtype=torch.long, device="cpu")

    def objective(w):
        coef = sums.tensor(w).requires_grad_()
        loss = sums.nll(name, logits(pilots, coef), aux, truth) + 0.5 * penalty * (coef @ coef)
        (grad,) = torch.autograd.grad(loss, coef)
        return loss.item(), grad.detach().numpy()

    res = minimize(
        objective, start, jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1.0e-6, ftol=1.0e-13, maxcor=16)
    )
    assert res.success and np.max(np.abs(res.jac)) < 0.005, (name, res.message, np.max(np.abs(res.jac)))
    return res.x, dict(objective=res.fun, iterations=res.nit, residual=float(np.max(np.abs(res.jac))))


def fit(notes, labels, penalty=PENALTY, steps=rd.STEPS):
    assert labels.shape == (notes.size, data.NQ)
    latent, parameters, checks = {}, {}, {}
    for name in steps:
        pilots, aux = inputs(notes.task(name, latent))
        parameters[name], checks[name] = learn(name, pilots, aux, labels, penalty)
        if name in ("social", "exercise"):
            latent[name] = logits(pilots, sums.tensor(parameters[name]))[0].numpy()
    return dict(parameters={k: w.tolist() for k, w in parameters.items()}, checks=checks, penalty=penalty)


def apply(notes, trained, backup, mode="fitted", collect=False, steps=rd.STEPS):
    assert mode in OPTIONS
    assert backup.shape == (notes.size, data.NQ, mk.KMAX)
    latent = {}
    predictions = {}
    trace = {}
    for name in steps:
        pilots, aux = inputs(notes.task(name, latent))
        coef = sums.tensor(trained["parameters"][name])
        if mode == "offset":
            coef = torch.zeros_like(coef)
        signals = logits(pilots, coef)
        if mode == "daily-mode":
            signals = [(v >= 0.5).double() for v in signals]
        if name in ("social", "exercise"):
            latent[name] = signals[0].numpy()
        if collect:
            trace[name] = [p.numpy() for p in signals]
        values = sums.solve(name, signals, aux)
        assert not predictions.keys() & values.keys()
        predictions.update(values)
    assert set(data.QUESTIONS) - predictions.keys() == set(rd.UNCHANGED) | (set(rd.STEPS) - set(steps))
    output = backup.copy()
    for key, column in predictions.items():
        output[:, data.QUESTIONS.index(key)] = column.numpy()
    assert output.min() >= -1.0e-11
    output = np.maximum(output, 0.0)
    output /= output.sum(-1, keepdims=True)
    model.margin(output)
    return (output, trace) if collect else output


@lru_cache(8)
def pages(seed, part):
    assert part in ("train", "dev", "calibration")
    names = rd.lexicon(daily.records(seed, "train"))
    return [rd.page(t, names) for t in daily.records(seed, part)]


def summary(s, method, note, probs, y):
    hit = probs.argmax(-1) == y
    bs = ((probs - mk.labels(y)) ** 2).sum(-1)
    print(
        s,
        method,
        note,
        int(hit.sum()),
        hit.size,
        round(hit.mean() * 100, 3),
        round(bs.mean(), 5),
        hit.sum(0).tolist(),
        flush=True,
    )


def develop(s, penalties, displays):
    start = monotonic()
    train, dev = [pages(s, part) for part in ("train", "dev")]
    y, v = [data.public(s, part)[1] for part in ("train", "dev")]
    base, _ = model.from_diaries(train, y, dev, model.PRIMARY)
    alt, _ = model.from_diaries(daily.cards(s, "train"), y, daily.cards(s, "dev"), model.PRIMARY)
    np.testing.assert_array_equal(base, alt)
    summary(s, "baseline", "same", base, v)
    for display in displays:
        a, b = [rd.Notes(c, display) for c in (train, dev)]
        for reg in penalties:
            fitdoc = fit(a, y, reg)
            for option in OPTIONS:
                out = apply(b, fitdoc, base, option)
                summary(s, display + "/" + str(reg), option, out, v)
            print("time", s, display, reg, round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("dev",))
    parser.add_argument("--seed", required=True, choices=data.SEEDS)
    parser.add_argument("--penalties", type=float, nargs="+", default=[PENALTY])
    parser.add_argument("--display", nargs="+", choices=rd.DISPLAYS, default=rd.DISPLAYS)
    args = parser.parse_args()
    develop(args.seed, args.penalties, args.display)
