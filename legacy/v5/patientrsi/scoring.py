"""Contrastive scoring and selection of high-scoring replies (GOAL §3.2-3.3). Pure functions.

* Contrast pair: S(a) = top-KEEP of {y_i : u_i > 0.5, y_i faithful} by u_i, and likewise S(a') by u'_j; both sides go
  into training. With a round threshold (GOAL G15) the condition is u_i >= tau instead (``tau`` below).
* Round threshold (G15): tau_r(f) = max(schedule[r], PS of the current model on family f in this rollout), so it rises
  with the rounds and never admits a reply below the current model's level; per side it is capped at the win rate an
  extreme reply would reach against the other side's reference replies (a higher tau could never be met).
* Null pair: among the 2K replies, those whose metric equals the pooled median (the low median, so that it is always
  attained) are high-scoring, at most KEEP per side.
* Fidelity is a veto: an unfaithful or invalid reply is never kept.
* Absolute-score ablation (§4.4): the judge's 1-5 rating of each reply replaces u; top-KEEP faithful replies per side
  with a rating of at least ``minimum``.
Ties keep the lower draw index (draws are i.i.d., so this is an unbiased tie-break).
* Lazy fidelity: each selection takes, per side, the first KEEP faithful replies of a candidate order that does not
  depend on fidelity (``*_order``). ``lazy_flags`` reads fidelity in that order and stops at the KEEP-th faithful
  reply, so the selection over its flags (unread = False) equals the selection over the flags of all replies.
"""

from collections.abc import Callable, Sequence
from statistics import median_low

from ocd_bench.metrics import compare


def top(scores: Sequence[float], eligible: Sequence[bool], keep: int) -> list[int]:
    order = sorted((i for i, ok in enumerate(eligible) if ok), key=lambda i: (-scores[i], i))
    return sorted(order[:keep])


def passes(u: float, tau: float | None) -> bool:
    """The contrast condition: u > 0.5 (GOAL §3.2), or u >= tau with a round threshold (G15)."""
    return u > 0.5 if tau is None else u >= tau


def select_contrast(
    u_a: Sequence[float],
    u_b: Sequence[float],
    ok_a: Sequence[bool],
    ok_b: Sequence[bool],
    keep: int,
    tau_a: float | None = None,
    tau_b: float | None = None,
) -> tuple[list[int], list[int]]:
    keep_a = top(u_a, [ok and passes(u, tau_a) for u, ok in zip(u_a, ok_a, strict=True)], keep)
    keep_b = top(u_b, [ok and passes(u, tau_b) for u, ok in zip(u_b, ok_b, strict=True)], keep)
    return keep_a, keep_b


def round_threshold(schedule: Sequence[float], r: int, current_ps: float) -> float:
    """tau_r(f) of G15: the schedule's value for round r (its last value after that) or the current PS, if higher."""
    return min(1.0, max(float(schedule[min(r, len(schedule)) - 1]), current_ps))


def reachable(m_other: Sequence[float], side: str, s: int, low: float, high: float) -> float:
    """The highest win rate a reply on ``side`` can reach against the other side's reference metric values, with the
    metric inside [low, high]: side a at its extreme in direction s, side b at the opposite extreme."""
    if side == "a":
        best = high if s > 0 else low
        return sum(compare(best, y, s) for y in m_other) / len(m_other)
    best = low if s > 0 else high
    return sum(compare(x, best, s) for x in m_other) / len(m_other)


def side_threshold(tau: float, attainable: float) -> float | None:
    """The threshold one side is held to: tau, capped at what it can reach; None if no reply can beat a tie."""
    return min(tau, attainable) if attainable > 0.5 else None


def short(u: Sequence[float], valid: Sequence[bool], tau: float | None, keep: int) -> bool:
    """Whether a side still lacks KEEP valid replies at the threshold (before the fidelity veto); a side with no
    reachable threshold is never short (resampling cannot help it)."""
    if tau is None:
        return False
    return sum(ok and x >= tau for x, ok in zip(u, valid, strict=True)) < keep


def select_null(
    m_a: Sequence[float], m_b: Sequence[float], ok_a: Sequence[bool], ok_b: Sequence[bool], keep: int
) -> tuple[list[int], list[int]]:
    center = median_low([*m_a, *m_b])
    keep_a = [i for i, (m, ok) in enumerate(zip(m_a, ok_a, strict=True)) if ok and m == center][:keep]
    keep_b = [i for i, (m, ok) in enumerate(zip(m_b, ok_b, strict=True)) if ok and m == center][:keep]
    return keep_a, keep_b


def select_absolute(
    s_a: Sequence[float],
    s_b: Sequence[float],
    ok_a: Sequence[bool],
    ok_b: Sequence[bool],
    keep: int,
    minimum: float,
) -> tuple[list[int], list[int]]:
    keep_a = top(s_a, [ok and s >= minimum for s, ok in zip(s_a, ok_a, strict=True)], keep)
    keep_b = top(s_b, [ok and s >= minimum for s, ok in zip(s_b, ok_b, strict=True)], keep)
    return keep_a, keep_b


def contrast_order(u: Sequence[float], valid: Sequence[bool], tau: float | None = None) -> list[int]:
    """The candidates of one side of ``select_contrast`` in the order it takes them (passing u, by u, ties by index)."""
    return sorted(
        (i for i, (x, ok) in enumerate(zip(u, valid, strict=True)) if ok and passes(x, tau)), key=lambda i: (-u[i], i)
    )


def null_orders(
    m_a: Sequence[float], m_b: Sequence[float], valid_a: Sequence[bool], valid_b: Sequence[bool]
) -> tuple[list[int], list[int]]:
    """The candidates of ``select_null`` per side: replies at the pooled low median, by index."""
    center = median_low([*m_a, *m_b])
    order_a = [i for i, (m, ok) in enumerate(zip(m_a, valid_a, strict=True)) if ok and m == center]
    order_b = [i for i, (m, ok) in enumerate(zip(m_b, valid_b, strict=True)) if ok and m == center]
    return order_a, order_b


def absolute_order(s: Sequence[float], valid: Sequence[bool], minimum: float) -> list[int]:
    """The candidates of one side of ``select_absolute``: rating >= minimum, by rating, ties by index."""
    return sorted(
        (i for i, (x, ok) in enumerate(zip(s, valid, strict=True)) if ok and x >= minimum), key=lambda i: (-s[i], i)
    )


def lazy_flags(
    orders: Sequence[Sequence[int]], keep: int, read: Callable[[list[int]], dict[int, bool]]
) -> dict[int, bool]:
    """Fidelity flags of the replies the selections can reach. ``orders`` holds one candidate order (reply ids) per
    selection slot; ``read`` returns the flags of a batch of reply ids. Each pass asks, per slot, for as many further
    candidates as it still lacks faithful replies, until no slot can use more."""
    known: dict[int, bool] = {}
    nexts = [0] * len(orders)
    while True:
        ask: list[int] = []
        for n, order in enumerate(orders):
            found = sum(known[j] for j in order[: nexts[n]])
            take = list(order[nexts[n] : nexts[n] + max(keep - found, 0)])
            nexts[n] += len(take)
            ask += take
        ask = [j for j in dict.fromkeys(ask) if j not in known]
        if not ask:
            return known
        flags = read(ask)
        known.update({j: bool(flags[j]) for j in ask})
