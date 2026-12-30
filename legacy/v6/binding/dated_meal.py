"""Infer monthly meal totals from the English reports and three coarse labels.

For one day there are at most three possible true totals and at most six
home counts. A balanced product of bivariate generating polynomials
gives the distribution of both sums. No predicted daily event is treated
as a label. The fixed noise offsets approximate the public generator.
"""

from dataclasses import dataclass
from math import comb
from time import monotonic

import numpy as np
import torch
from scipy.fft import next_fast_len
from scipy.optimize import minimize
from scipy.special import ndtr
from torch.nn import functional as F

from . import dated_sum as sums
from . import multi_source as data

TASKS = ("A3", "D2", "Ctrl1")
MIN_MEAL = 1
MAX_MEAL = 5
NOISE = (1 / 3, 0.15, 0.2)


def convolve(prob):
    """Multiply along the second axis. Extra zero-days are units."""
    b, n, r, c = prob.shape
    assert n > 0
    pad = 2 ** (n - 1).bit_length() - n
    if pad:
        identity = prob.new_zeros(b, pad, r, c)
        identity[:, :, 0, 0] = 1.0
        prob = torch.cat([prob, identity], dim=1)
    k = 1
    while prob.shape[1] > 1:
        k *= 2
        rows, cols = min(k, n) * (r - 1) + 1, min(k, n) * (c - 1) + 1
        size = next_fast_len(rows, real=True), next_fast_len(cols, real=True)
        transformed = torch.fft.rfft2(prob, s=size)
        joint = transformed[:, ::2] * transformed[:, 1::2]
        prob = torch.fft.irfft2(joint, s=size)[:, :, :rows, :cols]
    return prob[:, 0]


def probability(report, mean):
    """Rounded and clipped meal count prior."""
    high = ndtr((report + 0.5 - mean) / 0.45)
    low = ndtr((report - 0.5 - mean) / 0.45)
    return np.where(report == MAX_MEAL, 1.0, high) - np.where(report == MIN_MEAL, 0.0, low)


def overstate(observed, meals, home):
    """Probability of reporting the observed home count at the stated total."""
    weights = np.array([1.0])
    for chance in NOISE:
        weights = np.convolve(weights, [1 - chance, chance])
    return sum(w * (observed == np.minimum(meals, home + j)) for j, w in enumerate(weights))


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


@dataclass
class Side:
    base: torch.Tensor
    features: torch.Tensor
    category: torch.Tensor
    difference: torch.Tensor
    outside: torch.Tensor


def factors(notes):
    a, b, p = notes.self, notes.book, notes.profile

    def expand(x):
        return x[:, :, None, None]

    assert np.all(np.isfinite(a.meals)) and np.all(np.isfinite(a.home))
    assert np.all(a.home <= a.meals)
    report = expand(a.meals)
    cooked = expand(a.home)
    mean = report.mean(1, keepdims=True)
    shift = np.array([-1.0, 0.0, 1.0])[None, None, :, None]
    home = np.arange(6)[None, None, None, :]
    total = report + shift
    active = (total >= MIN_MEAL) & (total <= MAX_MEAL) & (home <= total)
    law = probability(total, mean)
    report_like = np.where(shift == 0, 0.5, 0.25) + 0.25 * ((total == 1) & (report == 1))
    count = np.maximum(total, home).astype(int)
    choose = np.array([[comb(j, k) for k in range(6)] for j in range(8)])
    prior = choose[count, home] * active
    emitted = overstate(cooked, report, home)
    support = prior * law * report_like * emitted
    assert (support.sum((2, 3)) > 0).all()
    # Stabilized individual fixed-point estimates, using only this person's text.
    proportion = np.clip((cooked.mean(1, keepdims=True) - 0.4) / mean, 0.05, 0.95)
    for _ in range(8):
        likelihood = proportion**home * (1 - proportion) ** (total - home)
        post = support * likelihood
        post /= post.sum((2, 3), keepdims=True)
        proportion = (1 + (post * home).sum((1, 2, 3), keepdims=True)) / (
            2 + (post * total).sum((1, 2, 3), keepdims=True)
        )
    # Exponential tilting of the fixed offsets. Center features within a
    # day so large or repeated counts cannot change the regularizer's units.
    d_m = total - report
    d_h = home - cooked
    charge = expand(b.delivery)
    has = expand(b.present)
    gap = (home < total).astype(float)
    lag = expand(np.isnan(p.social).astype(float))
    rate = expand(p.home / np.maximum(p.meals, 1))
    rate = np.where(np.isfinite(rate), rate, proportion)
    m_delta = expand(np.nan_to_num(p.meals - np.mean(a.meals, 1, keepdims=True)))
    z = (proportion - 0.5) * 3
    pool = [
        d_m,
        d_h,
        d_m * centered(report),
        d_h * centered(report),
        d_h * centered(cooked),
        gap,
        d_m * (mean - 2.7),
        d_h * (mean - 2.7),
        d_m * z,
        d_h * z,
        gap * z,
        (total - home) * charge,
        gap * charge,
        gap * has,
        d_h * lag,
        d_m * m_delta,
        d_h * (rate - proportion) * 3,
        gap * expand(notes.weekend),
    ]
    fields = []
    for f in pool:
        f = np.broadcast_to(f, post.shape)
        fields.append(np.where(support > 0, f - (f * post).sum((2, 3), keepdims=True), 0.0))
    features = np.stack(fields, -1)
    m0 = a.meals.sum(1) - a.meals.shape[1]
    grid_m = m0[:, None, None] + np.arange(2 * rdays(notes) + 1)[None, :, None]
    grid_h = np.arange(5 * rdays(notes) + 1)[None, None, :]
    label = (10 * grid_h >= 4 * grid_m).astype(int) + (10 * grid_h >= 7 * grid_m).astype(int)
    # A zero sum is impossible with the prior but receives the conventional label.
    label = np.where(grid_m > 0, label, 0)
    diff = np.abs(grid_h / rdays(notes) - p.home[:, :, None]) + np.abs(grid_m / rdays(notes) - p.meals[:, :, None])
    change = np.where(np.isnan(diff), 2, (diff > 1.0).astype(int))
    return Side(
        sums.tensor(np.where(support > 0, np.log(post + 1.0e-300), -1.0e6)),
        sums.tensor(features),
        torch.tensor(label),
        torch.tensor(change),
        sums.tensor(gap),
    )


def rdays(notes):
    return notes.self.meals.shape[1]


def infer(info, w, hard=False):
    score = info.base + info.features @ w
    posterior = torch.softmax(score.flatten(2), 2)
    if hard:
        posterior = F.one_hot(posterior.argmax(2), posterior.shape[2]).double()
    posterior = posterior.reshape_as(score)
    law = convolve(posterior)
    assert abs(law.detach().sum((1, 2)) - 1).max() < 1.0e-9
    assert law.detach().min() > -1.0e-9
    outside = (posterior * info.outside).sum((2, 3)).clamp(0.0, 1.0)
    return dict(
        A3=sums.classes(law, info.category),
        D2=sums.classes(law, info.difference),
        Ctrl1=sums.cut(outside[:, -7:], 2, 4),
    )


def fit(info, y, penalty=3.0):
    truth = torch.tensor(y, dtype=torch.long)

    def objective(x):
        w = sums.tensor(x).requires_grad_()
        out = infer(info, w)
        cell = torch.stack([p[torch.arange(len(p)), truth[:, data.QUESTIONS.index(q)]] for q, p in out.items()])
        loss = -torch.log(1.0e-7 + cell).sum() + 0.5 * penalty * (w @ w)
        (grad,) = torch.autograd.grad(loss, w)
        return loss.item(), grad.detach().numpy()

    start = np.zeros(info.features.shape[-1])
    t = monotonic()
    res = minimize(
        objective, start, method="L-BFGS-B", jac=True, options=dict(maxiter=240, maxcor=16, ftol=1.0e-12, gtol=0.00001)
    )
    if not res.success or abs(res.jac).max() > 0.02:
        raise ValueError((res.message, res.nit, np.max(np.abs(res.jac))))
    return dict(
        coef=res.x.tolist(),
        seconds=monotonic() - t,
        nit=res.nit,
        residual=float(np.max(np.abs(res.jac))),
        penalty=penalty,
    )


def predict(info, trained, mode="fitted"):
    w = sums.tensor(trained["coef"])
    if mode == "offset":
        w = torch.zeros_like(w)
    answers = infer(info, w, mode == "daily-mode")
    out = {}
    for task, p in answers.items():
        array = np.maximum(p.numpy(), 0.0)
        np.testing.assert_allclose(array.sum(1), 1.0, atol=1.0e-9)
        out[task] = array / array.sum(1, keepdims=True)
    return out


def tests():
    from scipy.signal import convolve2d

    rng = np.random.default_rng(6444)
    for n in (1, 2, 3, 7, 30):
        x = rng.random((3, n, 3, 6))
        x /= x.sum((2, 3), keepdims=True)
        y = convolve(sums.tensor(x)).numpy()
        for a, b in zip(x, y, strict=True):
            z = np.ones((1, 1))
            for q in a:
                z = convolve2d(z, q)
            np.testing.assert_allclose(b, z, atol=1.0e-12)
    small = sums.tensor(rng.random((1, 3, 2, 2))).requires_grad_()
    assert torch.autograd.gradcheck(convolve, (small,))
    print("Polynomial product matches direct convolution and finite differences")


def develop(seed):
    from . import dated_fit as daily
    from . import dated_read as rd

    a, b = [factors(rd.Notes(daily.pages(seed, part))) for part in ("train", "dev")]
    labels, y = [data.public(seed, part)[1] for part in ("train", "dev")]
    print("features", a.features.shape, b.features.shape, flush=True)
    trained = fit(a, labels)
    print("learned", trained["seconds"], trained["nit"], trained["residual"], flush=True)
    for mode in daily.OPTIONS:
        correct = []
        bs = []
        for q, p in predict(b, trained, mode).items():
            target = y[:, data.QUESTIONS.index(q)]
            correct.append(int((p.argmax(-1) == target).sum()))
            bs.extend(((p - np.eye(4)[target]) ** 2).sum(1))
        print(
            seed,
            "meals",
            mode,
            sum(correct),
            len(bs),
            round(100 * sum(correct) / len(bs), 3),
            round(np.mean(bs), 5),
            correct,
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["dev", "test"])
    p.add_argument("--seed", choices=data.SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "test":
        tests()
    else:
        develop(args.seed)
