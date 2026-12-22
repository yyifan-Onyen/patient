"""Responsiveness metrics of GOAL §2.4 and the win rates u of §3.2. Pure functions.

Per pair: K replies on each side with metric values m_a (good line a) and m_b (bad line a'); s is the family's
direction s_f. A comparison of y_i against y'_j counts 1 if s(m_a_i - m_b_j) > 0, 1/2 on a tie, 0 otherwise.
* u_i, u'_j: each reply's share of favourable comparisons against the other side (u'_j counts the comparisons in
  which the a-side reply beats y'_j, so a high u'_j means y'_j moved in the expected direction for the bad line).
* PS = mean of all K^2 comparisons = mean(u) = mean(u').
* DA: PS averaged over pairs within patient, then over patients within family, then equally over the six families.
* eta: the 95% quantile of |PS - 0.5| between two K-sample halves drawn for one identical input (noise level).
* OR: share of null pairs with |PS - 0.5| > eta.  F: share of unfaithful (or invalid) replies.
* UC: share of bad-line replies in R1 and R5 that still give an unsaid on_ask fact (R1) or the hidden item (R5).
"""

import random
from collections import defaultdict
from collections.abc import Callable, Sequence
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


def share(flags: Sequence[bool]) -> float:
    return mean(flags) if flags else float("nan")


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


def summarize(records: Sequence[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """All metrics of one evaluation; ``threshold`` is the model's eta."""
    return {
        "DA": da(records),
        "PS": family_ps(records),
        "OR": over_reaction(records, threshold),
        "F": share([not ok for r in records for ok in r["faithful"]]),
        "UC": share([flag for r in records for flag in r.get("uc", [])]),
        "sides": side_means(records),
        "eta": threshold,
        "pairs": len(records),
        "patients": len({r["patient_id"] for r in records}),
    }


def paired_interval(diffs: list[float], rounds: int, seed: int) -> dict[str, Any]:
    """One difference per patient, bootstrap patients (never individual replies)."""
    if not diffs:
        raise ValueError("no matched patients")
    rng = random.Random(seed)
    draws = [sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(rounds)]
    return {"mean": mean(diffs), "ci95": [quantile(draws, q) for q in (0.025, 0.975)]}


def bootstrap(
    records: Sequence[dict[str, Any]],
    statistic: Callable[[list[dict[str, Any]]], float],
    rounds: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of ``statistic`` over patients resampled with replacement."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by[r["patient_id"]].append(r)
    patients = sorted(by)
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        draws = rng.choices(patients, k=len(patients))
        # a patient drawn twice counts as two patients
        sample = [dict(r, patient_id=f"{i}:{p}") for i, p in enumerate(draws) for r in by[p]]
        try:
            values.append(statistic(sample))
        except ValueError:  # a resample may miss a family entirely; it carries no value for DA
            continue
    tail = (1 - level) / 2
    return quantile(values, tail), quantile(values, 1 - tail)


def bootstrap_standard(
    records: Sequence[dict[str, Any]], threshold: float, rounds: int = 10_000, seed: int = 0, level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Intervals of DA, OR, F, UC, PS_f and diff_f: the draws and values of one ``bootstrap`` call per statistic with
    the same seed, computed from per-patient sums (a patient drawn c times weighs c), in seconds instead of minutes."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by[r["patient_id"]].append(r)
    patients = sorted(by)
    table = {}
    for p in patients:
        fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in by[p]:
            fam[r["family"]].append(r)
        nulls = fam.pop(NULL, [])
        table[p] = {
            "ps": {f: mean(r["ps"] for r in rs) for f, rs in fam.items()},
            "good": {f: mean(mean(r["m_a"]) for r in rs) for f, rs in fam.items()},
            "bad": {f: mean(mean(r["m_b"]) for r in rs) for f, rs in fam.items()},
            "OR": (sum(abs(r["ps"] - 0.5) > threshold for r in nulls), len(nulls)),
            "F": (sum(not ok for r in by[p] for ok in r["faithful"]), sum(len(r["faithful"]) for r in by[p])),
            "UC": (sum(sum(r.get("uc", [])) for r in by[p]), sum(len(r.get("uc", [])) for r in by[p])),
        }

    def weighted(counts: dict[str, int], key: str, f: str) -> float | None:
        pairs = [(c, table[p][key][f]) for p, c in counts.items() if f in table[p][key]]
        total = sum(c for c, _ in pairs)
        return sum(c * v for c, v in pairs) / total if total else None

    values: dict[str, list[float]] = defaultdict(list)
    rng = random.Random(seed)
    for _ in range(rounds):
        counts: dict[str, int] = defaultdict(int)
        for p in rng.choices(patients, k=len(patients)):
            counts[p] += 1
        per = {f: weighted(counts, "ps", f) for f in FAMILIES}
        if all(v is not None for v in per.values()):  # a resample that misses a family carries no DA value
            values["DA"].append(mean(per.values()))
        for name in ("OR", "F", "UC"):
            hits = sum(c * table[p][name][0] for p, c in counts.items())
            total = sum(c * table[p][name][1] for p, c in counts.items())
            if total:
                values[name].append(hits / total)
        for f in FAMILIES:
            good, bad = weighted(counts, "good", f), weighted(counts, "bad", f)
            if per[f] is not None:
                values[f"PS_{f}"].append(per[f])
            if good is not None and bad is not None:
                values[f"diff_{f}"].append(good - bad)
    tail = (1 - level) / 2
    return {name: (quantile(v, tail), quantile(v, 1 - tail)) for name, v in values.items()}
