"""Responsiveness metrics of the paper. Pure functions.

Per pair: K replies on each side with metric values m_a (reference line a) and m_b (edited line a'); s is the family's
expected direction. A comparison of y_i against y'_j counts 1 if s(m_a_i - m_b_j) > 0, 1/2 on a tie, 0 otherwise.
* u_i, u'_j: each reply's share of favourable comparisons against the other side.
* PS = mean of all K^2 comparisons = mean(u) = mean(u').
* DA: PS averaged over pairs within patient, then over patients within family, then equally over the six families.
* eta: the 95% quantile of |PS - 0.5| between two samples drawn for one identical input (noise level).
* OR: share of null pairs with |PS - 0.5| > eta.
"""

from collections import defaultdict
from collections.abc import Sequence
from statistics import mean
from typing import Any

from ocd_bench.spec import FAMILIES, NULL


def compare(x: float, y: float, s: int) -> float:
    d = s * (x - y)
    return 1.0 if d > 0 else 0.5 if d == 0 else 0.0


def win_rates(m_a: Sequence[float], m_b: Sequence[float], s: int) -> tuple[list[float], list[float]]:
    u = [mean(compare(x, y, s) for y in m_b) for x in m_a]
    u_prime = [mean(compare(x, y, s) for x in m_a) for y in m_b]
    return u, u_prime


def ps(m_a: Sequence[float], m_b: Sequence[float], s: int) -> float:
    return mean(compare(x, y, s) for x in m_a for y in m_b)


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (type 7, as numpy's default)."""
    if not values:
        raise ValueError("quantile of no values")
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def eta(split_ps: Sequence[float], q: float = 0.95) -> float:
    return quantile([abs(p - 0.5) for p in split_ps], q)


def family_ps(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Mean PS per family: pairs averaged within patient first, then over patients."""
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["family"] != NULL:
            by[r["family"]][r["patient_id"]].append(r["ps"])
    return {f: mean(mean(v) for v in by[f].values()) for f in FAMILIES if f in by}


def da(records: Sequence[dict[str, Any]]) -> float:
    per = family_ps(records)
    missing = [f for f in FAMILIES if f not in per]
    if missing:
        raise ValueError(f"DA needs all six families; missing {missing}")
    return mean(per[f] for f in FAMILIES)


def over_reaction(records: Sequence[dict[str, Any]], threshold: float) -> float:
    nulls = [r["ps"] for r in records if r["family"] == NULL]
    return mean(abs(p - 0.5) > threshold for p in nulls) if nulls else float("nan")


def side_means(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per family: mean metric under the good and the bad line (patient-averaged) and their difference."""
    by: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["family"] != NULL:
            by[r["family"]][r["patient_id"]].append((mean(r["m_a"]), mean(r["m_b"])))
    out = {}
    for f in FAMILIES:
        if f not in by:
            continue
        good = mean(mean(a for a, _ in v) for v in by[f].values())
        bad = mean(mean(b for _, b in v) for v in by[f].values())
        out[f] = {"good": good, "bad": bad, "diff": good - bad}
    return out
