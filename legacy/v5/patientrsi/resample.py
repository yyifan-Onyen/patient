"""Round threshold and resampling of a PatientRSI rollout (GOAL G15).

After the K reference draws per side, each contrast side is held to tau_r(f) (``scoring.round_threshold``), capped at
the win rate it can reach against the other side's K reference replies (``scoring.reachable``). A side with fewer
than KEEP valid replies at its threshold gets K further draws from the same model, scored against those reference
replies, until it has KEEP or the side reaches ``rsi.max_draws`` draws. The fidelity veto is read afterwards, lazily,
as before (``rollout.lazy_fidelity``).

Absolute-score ablation (§4.4) with G15 (todo A3): the 1-5 rating replaces u; a side is held to
tau_r(f) = max(absolute_threshold[r], the current model's mean rating on family f in this rollout) and resampled the
same way (new draws are rated, not read), so the ablation gets the same draw budget and the same rising threshold.
"""

import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench import readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.metrics import compare
from ocd_bench.spec import NULL, direction
from legacy.v5.patientrsi import scoring

Side = tuple[str, str]  # (item id, side)


def family_thresholds(
    records: list[dict[str, Any]], items: dict[str, dict[str, Any]], schedule: list[float], r: int
) -> dict[str, float]:
    """tau_r(f) per contrast family, from the current model's PS on this rollout's reference draws."""
    per: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if items[rec["item_id"]]["family"] != NULL:
            per[items[rec["item_id"]]["family"]].append(rec["ps"])
    return {f: scoring.round_threshold(schedule, r, mean(v)) for f, v in per.items()}


def side_thresholds(
    records: list[dict[str, Any]], items: dict[str, dict[str, Any]], taus: dict[str, float]
) -> dict[Side, float]:
    """Each contrast side's threshold; ``inf`` for a side that no reply can win (it is neither resampled nor kept).
    The metric range is the one observed in the family's reference draws."""
    values: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        values[items[rec["item_id"]]["family"]] += rec["m_a"] + rec["m_b"]
    out = {}
    for rec in records:
        item = items[rec["item_id"]]
        f = item["family"]
        if f == NULL:
            continue
        s, low, high = direction(item["base_family"]), min(values[f]), max(values[f])
        for side, other in (("a", rec["m_b"]), ("b", rec["m_a"])):
            tau = scoring.side_threshold(taus[f], scoring.reachable(other, side, s, low, high))
            out[(rec["item_id"], side)] = math.inf if tau is None else tau
    return out


def absolute_thresholds(
    records: list[dict[str, Any]], items: dict[str, dict[str, Any]], scores: list[float], schedule: list[float], r: int
) -> dict[str, float]:
    """The absolute-score ablation's tau_r(f): max(schedule[r], mean rating of the family's valid reference draws)."""
    per: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        f = items[rec["item_id"]]["family"]
        if f != NULL:
            per[f] += [scores[i] for i in rec["replies_a"] + rec["replies_b"] if scores[i] > 0]  # 0 = invalid
    floor = float(schedule[min(r, len(schedule)) - 1])
    return {f: max(floor, mean(v)) if v else floor for f, v in per.items()}


def absolute_side_thresholds(
    records: list[dict[str, Any]], items: dict[str, dict[str, Any]], taus: dict[str, float]
) -> dict[Side, float]:
    """Every contrast side gets its family's threshold (a rating of 5 is always within reach)."""
    out = {}
    for rec in records:
        f = items[rec["item_id"]]["family"]
        if f != NULL:
            out[(rec["item_id"], "a")] = out[(rec["item_id"], "b")] = taus[f]
    return out


def side_values(rec: dict[str, Any], side: str, scores: list[float] | None) -> list[float]:
    """The values a side's selection compares with its threshold: u, or the ratings (absolute-score ablation)."""
    return rec[f"u_{side}"] if scores is None else [scores[i] for i in rec[f"replies_{side}"]]


def short_sides(
    records: list[dict[str, Any]],
    replies: list[dict[str, Any]],
    taus: dict[Side, float],
    keep: int,
    scores: list[float] | None = None,
) -> list[tuple[dict[str, Any], str]]:
    out = []
    for rec in records:
        for side in ("a", "b"):
            tau = taus.get((rec["item_id"], side))
            if tau is None or math.isinf(tau):
                continue
            ok = [readings.valid(replies[i]) for i in rec[f"replies_{side}"]]
            if scoring.short(side_values(rec, side, scores), ok, tau, keep):
                out.append((rec, side))
    return out


def resample(
    config: dict[str, Any],
    workers: Workers,
    model: str,
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    records: list[dict[str, Any]],
    taus: dict[Side, float],
    folder: Path,
    scores: list[float] | None = None,
    rate: Callable[[list[dict[str, Any]], Path], list[float]] | None = None,
) -> list[dict[str, int]]:
    """Extends ``replies`` and each record's ``replies_<side>`` / ``u_<side>`` in place; returns per-batch counts.
    Batch b draws k = bK .. (b+1)K - 1 (new seeds) and is stored in ``folder/draws-<b>`` (resumable).
    Absolute-score ablation: with ``scores`` and ``rate`` (ratings of new replies, stored in the given folder) the new
    draws are rated instead of read and their ratings appended to ``scores``; ``u_<side>`` is then not extended."""
    k, keep = int(config["k"]), int(config["rsi"]["keep"])
    plan, judges = sampling.reading_plan(config)
    chunk, seed = int(config["inference"]["stage_chunk"]), int(config["seed"])
    stats = []
    for b in range(1, int(config["rsi"]["max_draws"]) // k):
        need = short_sides(records, replies, taus, keep, scores)
        if not need:
            break
        rows = []
        for side in ("a", "b"):
            todo = [items[rec["item_id"]] for rec, s in need if s == side]
            rows += sampling.patient_rows(todo, cards, "standard", k, (side,), seed, start=b * k)
        new = sampling.sample(
            workers, model, rows, config["decoding"]["train"], folder / f"draws-{b}" / "replies", chunk
        )
        by_id = {rec["item_id"]: rec for rec in records}
        stats.append({"batch": b, "sides": len(need), "replies": len(new)})
        if scores is not None and rate is not None:
            for reply, value in zip(new, rate(new, folder / f"draws-{b}" / "ratings"), strict=True):
                by_id[reply["item_id"]][f"replies_{reply['side']}"].append(len(replies))
                scores.append(value)
                replies.append(reply)
            continue
        requests = [q for q in sampling.reading_rows(items, cards, new, plan) if q["key"].split(":")[0] != "fidelity"]
        store = folder / f"draws-{b}" / "readings"
        labels = sampling.read(workers, judges, requests, config["decoding"]["judge"], store, chunk)
        answers = sampling.answers_by_reply(requests, labels)
        for n, reply in enumerate(new):
            rec, item = by_id[reply["item_id"]], items[reply["item_id"]]
            s, m = direction(item["base_family"]), readings.metric(item, answers.get(n))
            u = (
                mean(compare(m, y, s) for y in rec["m_b"])
                if reply["side"] == "a"
                else mean(compare(x, m, s) for x in rec["m_a"])
            )
            rec[f"replies_{reply['side']}"].append(len(replies))
            rec[f"u_{reply['side']}"].append(u)
            replies.append(reply)
    return stats
