"""Exact distributions of short counts and ratios, with autograd on CPU.

One set of dates is one row. Only the monthly target enters the likelihood.
The word 'exact' refers to propagation under the fitted independent-day
model. The probability model itself is an approximation.
"""

from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from .multi_source import QUESTIONS

DTYPE = torch.float64


def tensor(v):
    return torch.as_tensor(v, dtype=DTYPE, device="cpu")


def counts(*choices):
    """Convolve independent laws. choices[j] gives P(day contributes j)."""
    b, n = choices[0].shape
    assert len(choices) > 1
    weights = torch.stack(choices, -1)
    z = weights.new_ones(b, 1)
    width = len(choices) - 1
    for i in range(n):
        z = sum(F.pad(z * weights[:, i, j : j + 1], (j, width - j)) for j in range(width + 1))
    return z


def bernoulli(p):
    return counts(1 - p, p)


def classes(dist, codes):
    """Push the count law through a row-dependent map into four slots."""
    b = dist.shape[0]
    ix = codes.long().expand_as(dist)
    return dist.new_zeros(b, 4).scatter_add(1, ix.reshape(b, -1), dist.reshape(b, -1))


def cut(p, low, high):
    k = torch.arange(p.shape[1] + 1)
    return classes(bernoulli(p), (k >= low).long() + (k >= high).long())


def gap(p, scope):
    """No positives, both states, all positive. Empty scope gives category 0."""
    take = p * scope
    nothing = (1 - take).prod(1)
    every = (1 - (1 - p) * scope).prod(1) * (scope.sum(1) > 0)
    return torch.stack((nothing, 1 - nothing - every, every, nothing * 0), 1)


def social_plan(day, plan):
    # Last 14 days. Inclusive lower and strict upper cut.
    lead = day[:, -14:]
    selected = plan[:, -14:]
    n = selected.sum(1, keepdim=True)
    k = torch.arange(lead.shape[1] + 1)
    code = (4 * k >= n).long() + (2 * k > n).long()
    matched = classes(bernoulli(lead * selected), torch.where(n == 0, 3, code))
    # All 30 days. Reassign the event of zero social days, a subset
    # of the event of zero unplanned activities.
    unplanned = cut(day * (1 - plan), 4, 7)
    no_days = (1 - day).prod(1, keepdim=True)
    unplanned = unplanned + no_days * tensor([-1, 0, 0, 1])
    return matched, unplanned


def frequency(day, usual):
    k = torch.arange(day.shape[1] + 1, dtype=DTYPE)
    delta = k / (day.shape[1] / 7.0) - usual[:, None]
    code = (delta >= -1).long() + (delta > 1).long()
    return classes(bernoulli(day), torch.where(torch.isnan(delta), 3, code))


def trend(day, second, first=14):
    """Condition the second event on the first. Count events, not days."""
    factors = 1 - day, day * (1 - second), day * second
    a = counts(*(q[:, :first] for q in factors))
    b = counts(*(q[:, first:] for q in factors))
    early = torch.arange(a.shape[1], dtype=DTYPE) / first
    late = torch.arange(b.shape[1], dtype=DTYPE) / (day.shape[1] - first)
    difference = late[None, :] - early[:, None]
    code = (difference >= -0.15).long() + (difference > 0.15).long()
    return classes(a[:, :, None] * b[:, None, :], code)


def bivariate(day, conditional):
    """Axes count misses and hits within the random denominator."""
    n = day.shape[1]
    z = day.new_ones(len(day), 1, 1)
    weights = torch.stack([1 - day, day * (1 - conditional), day * conditional], -1)
    for i in range(n):
        w = weights[:, i]
        z = (
            F.pad(z * w[:, 0, None, None], (0, 1, 0, 1))
            + F.pad(z * w[:, 1, None, None], (0, 1, 1, 0))
            + F.pad(z * w[:, 2, None, None], (1, 0, 0, 1))
        )
    return z


def fraction(day, conditional, short=False):
    z = bivariate(day, conditional)
    hit = torch.arange(z.shape[-1])[None, :]
    n = hit + hit.T
    code = (10 * hit >= 3 * n).long() + (10 * hit > (6 if short else 7) * n).long()
    special = torch.where(n <= 2, 1, code) if short else torch.where(n == 0, 3, code)
    return classes(z, special)


def dominant(first, second):
    """Each day belongs to at most one of the two named classes."""
    n = first.shape[1]
    a, b = [bernoulli(p)[:, n // 2 + 1 :].sum(1) for p in (first, second)]
    return torch.stack((1 - a - b, a, b, a * 0), 1)


def context(late, work, social):
    """Work takes precedence. The two strict majorities cannot coincide."""
    n = late.shape[1]
    none = (1 - late).prod(1)

    def majority(q):
        # excess > 0, with contributions -1, 0, +1 shifted up by one.
        return counts(late * (1 - q), 1 - late, late * q)[:, n + 1 :].sum(1)

    a, b = majority(work), majority((1 - work) * social)
    return torch.stack((a, b, 1 - none - a - b, none), 1)


def solve(name, signals, aux):
    """Return all monthly targets supervised by the current local law."""
    p = signals[0]
    if name == "social":
        a, b = social_plan(p, aux[0])
        return dict(C2=a, F1=b)
    if name == "exercise":
        return dict(B2=frequency(p, aux[0]), F2=gap(p, aux[1]))
    if name == "A1":
        return {name: cut(p, 10, 20)}
    if name == "A2":
        return {name: cut(p, 4, 8)}
    if name == "Ctrl1":
        return {name: cut(p[:, -7:], 2, 4)}
    if name == "Ctrl2":
        return {name: cut(p[:, -7:], 1, 3)}
    if name == "F3":
        return {name: gap(p, aux[0])}
    if name == "C3":
        late, early = signals
        return {name: dominant(late[:, -14:], ((1 - late) * early)[:, -14:])}
    if name == "D1":
        return {name: trend(aux[0], p)}
    if name == "E1":
        late, work = signals
        return {name: context(late, work, aux[0])}
    if name in ("E2", "G1", "G2"):
        return {name: fraction(aux[0], p, short=name == "E2")}
    raise ValueError(name)


def nll(name, signals, aux, truth):
    out = solve(name, signals, aux)
    correct = [probs[torch.arange(len(probs)), truth[:, QUESTIONS.index(q)]] for q, probs in out.items()]
    # A small floor handles structural impossibilities and steep transitions.
    return -torch.log(torch.stack(correct) + 1.0e-8).sum()


def tests():
    """Enumerate small independent categorical sequences. Test all partials."""
    rng = np.random.default_rng(4087)
    for n in range(2, 7):
        day, p, q = [tensor(rng.random((3, n))) for _ in range(3)]

        def brute(probs, classifier):
            n = probs[0].shape[1]
            rows = np.zeros((len(probs[0]), 4))
            weights = torch.stack(probs, -1).numpy()
            for seq in product(range(len(probs)), repeat=n):
                score = classifier(np.asarray(seq))
                rows[:, score] += weights[:, np.arange(n), seq].prod(1)
            return rows

        def label(v):
            total = int((v > 0).sum())
            if total == 0:
                return 3
            s = (v == 2).sum() / total
            return int(s >= 0.3) + int(s > 0.7)

        choices = [1 - day, day * (1 - p), day * p]
        np.testing.assert_allclose(fraction(day, p), brute(choices, label), atol=1.0e-12)

        def change(v):
            diff = v[1:].mean() - v[0]
            return int(diff >= -0.15) + int(diff > 0.15)

        np.testing.assert_allclose(trend(day, p, 1), brute(choices, change), atol=1.0e-12)

        def verdict(v):
            active = (v > 0).sum()
            if active == 0:
                return 3
            if (v == 1).sum() > active / 2:
                return 0
            if (v == 2).sum() > active / 2:
                return 1
            return 2

        choices = [1 - day, day * p, day * (1 - p) * q, day * (1 - p) * (1 - q)]
        np.testing.assert_allclose(context(day, p, q), brute(choices, verdict), atol=1.0e-12)
    day, p, q = [tensor(rng.random((1, 4))).requires_grad_() for _ in range(3)]
    for f, args in [
        (context, (day, p, q)),
        (trend, (day, p, 2)),
        (fraction, (day, p)),
        (dominant, (0.5 * day, 0.5 * p)),
        (social_plan, (day, tensor([[1, 1, 0, 0]]))),
    ]:
        assert torch.autograd.gradcheck(f, args)
    day = tensor([[1] * 21 + [0] * 9, [1] * 9 + [0] * 21, [0] * 30])
    weights = torch.ones_like(day)
    assert fraction(weights, day).argmax(1).tolist() == [1, 1, 0]
    assert fraction(day, weights, True).argmax(1).tolist() == [2, 2, 1]
    assert gap(weights, day).argmax(1).tolist() == [2, 2, 0]
    print("Exact factors, strict boundaries, empty sets and finite differences passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    tests()
