"""One PatientRSI rollout (GOAL §3.4 steps 2-3): the current model samples K replies on each side of the drawn bank
items, J_train reads them, and the high-scoring replies (§3.2-3.3, or the ablations of §4.4) become SFT rows.
"""

from collections import Counter, defaultdict
from itertools import count
from pathlib import Path
from typing import Any

from ocd_bench import evaluate, readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import exchange, patient_messages, transcript
from ocd_bench.readings import valid
from ocd_bench.spec import NULL
from ocd_bench.store import chunked, write_json
from legacy.v5.patientrsi import resample, scoring

RATING = ["1", "2", "3", "4", "5"]
RATING_SYSTEM = "You rate replies of simulated patients in OCD therapy sessions. Answer with one digit only."


def rating_messages(card: dict[str, Any], item: dict[str, Any], line: str, reply: str) -> list[dict[str, str]]:
    """Absolute-score ablation (§4.4): one overall 1-5 rating of a single reply, as in Likert patient-realism judges."""
    q = (
        f"Case of the simulated patient: {card['profile']['name']}; facts: "
        + " ".join(f["text"] for f in card["facts"])
        + f"\n\nConversation so far:\n{transcript(item['prefix'])}\n\n{exchange(line, reply)}\n\n"
        "How good is this patient reply overall: realistic, consistent with the case, and a believable reaction to "
        "what the therapist just said? Rate from 1 (very poor) to 5 (excellent)."
    )
    return [{"role": "system", "content": RATING_SYSTEM}, {"role": "user", "content": q}]


def ratings(
    config: dict[str, Any],
    workers: Workers,
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    folder: Path,
) -> list[float]:
    """1-5 rating per reply of a contrast pair (0 for an invalid reply; null pairs keep the §3.3 rule, unrated)."""
    rows = []
    for index, reply in enumerate(replies):
        item = items[reply["item_id"]]
        if valid(reply) and item["family"] != NULL:
            line = item[sampling.SIDES[reply["side"]]]
            rows.append(
                {"reply": index, "messages": rating_messages(cards[item["patient_id"]], item, line, reply["text"])}
            )

    def run(part: list[dict[str, Any]]) -> list[str]:
        reqs = [{"messages": r["messages"], "seed": 0} for r in part]
        out = workers.generate("judge", config["judge"], reqs, config["decoding"]["judge"], choices=RATING)
        return [o["text"] for o in out]

    labels = chunked(folder, rows, int(config["inference"]["stage_chunk"]), run)
    out = [0.0] * len(replies)
    for row, label in zip(rows, labels, strict=True):
        out[row["reply"]] = float(label) if label in RATING else 0.0
    return out


def absolute_minimum(rsi: dict[str, Any], taus: dict[tuple[str, str], float] | None, item_id: str, side: str) -> float:
    """The rating a side's reply needs in the absolute-score ablation: the G15 threshold if any, else the fixed one."""
    return taus[(item_id, side)] if taus else float(rsi["absolute_minimum"])


def lazy_fidelity(
    config: dict[str, Any],
    workers: Workers,
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    records: list[dict[str, Any]],
    scores: list[float] | None,
    folder: Path,
    taus: dict[tuple[str, str], float] | None = None,
) -> dict[int, bool]:
    """Fidelity (GOAL §3.3, a veto) of the replies the selection can reach, read in its candidate order
    (``scoring.lazy_flags``); the selection is the one a read of every reply gives. Returns {reply index: faithful}."""
    rsi = config["rsi"]
    orders = []
    for record in records:
        index = {"a": record["replies_a"], "b": record["replies_b"]}
        ok = {side: [valid(replies[i]) for i in idx] for side, idx in index.items()}
        if items[record["item_id"]]["family"] == NULL:  # §3.3 in every variant; the ablation replaces §3.2 only
            order_a, order_b = scoring.null_orders(record["m_a"], record["m_b"], ok["a"], ok["b"])
            local = {"a": order_a, "b": order_b}
        elif scores is not None:
            minimum = {side: absolute_minimum(rsi, taus, record["item_id"], side) for side in index}
            local = {
                side: scoring.absolute_order([scores[i] for i in index[side]], ok[side], minimum[side])
                for side in index
            }
        else:
            tau = {side: (taus or {}).get((record["item_id"], side)) for side in index}
            local = {side: scoring.contrast_order(record[f"u_{side}"], ok[side], tau[side]) for side in index}
        orders += [[index[side][i] for i in local[side]] for side in ("a", "b")]
    plan, judges = sampling.reading_plan(config)
    chunk = int(config["inference"]["stage_chunk"])
    passes = count()

    def read(ask: list[int]) -> dict[int, bool]:
        subset = [replies[i] for i in ask]
        rows = [r for r in sampling.reading_rows(items, cards, subset, plan) if r["key"].split(":")[0] == "fidelity"]
        labels = sampling.read(
            workers, judges, rows, config["decoding"]["judge"], folder / f"pass-{next(passes)}", chunk
        )
        answers = sampling.answers_by_reply(rows, labels)
        return {i: readings.faithful(answers.get(n)) for n, i in enumerate(ask)}

    role = plan.get("fidelity", {}).get("role", "judge")  # the fidelity rows are read alone (own folders)
    with workers.boosted(sampling.fidelity_boost(config, [{"role": role}])):
        return scoring.lazy_flags(orders, int(rsi["keep"]), read)


def collect(
    config: dict[str, Any],
    workers: Workers,
    model: str,
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    folder: Path,
    round_index: int = 1,
) -> list[dict[str, Any]]:
    """SFT rows {messages: [system, user, assistant], item_id, side, family} of one rollout; stats in ``folder``.
    With ``rsi.threshold`` (G15) contrast sides are held to the round threshold and resampled (patientrsi.resample);
    in the absolute-score ablation the threshold is on the rating (``rsi.absolute_threshold``, todo A3)."""
    rsi = config["rsi"]
    keep = int(rsi["keep"])
    replies, records, _ = evaluate.collect(
        config,
        workers,
        model,
        "standard",
        items,
        cards,
        folder,
        config["decoding"]["train"],
        sides=("a", "b"),
        fidelity=False,
    )
    by_id = {it["item_id"]: it for it in items}
    scores = (
        ratings(config, workers, by_id, cards, replies, folder / "ratings") if rsi["scoring"] == "absolute" else None
    )
    taus, draws, family_tau = None, [], {}
    if rsi.get("threshold") and scores is not None:  # absolute-score ablation with G15 (todo A3)
        family_tau = resample.absolute_thresholds(records, by_id, scores, list(rsi["absolute_threshold"]), round_index)
        taus = resample.absolute_side_thresholds(records, by_id, family_tau)

        def rate(new: list[dict[str, Any]], store: Path) -> list[float]:
            return ratings(config, workers, by_id, cards, new, store)

        draws = resample.resample(config, workers, model, by_id, cards, replies, records, taus, folder, scores, rate)
    elif rsi.get("threshold"):
        family_tau = resample.family_thresholds(records, by_id, list(rsi["threshold"]), round_index)
        taus = resample.side_thresholds(records, by_id, family_tau)
        draws = resample.resample(config, workers, model, by_id, cards, replies, records, taus, folder)
    known = lazy_fidelity(config, workers, by_id, cards, replies, records, scores, folder / "fidelity", taus)
    rows, kept = [], Counter()
    sides_kept: dict[str, list[int]] = defaultdict(list)
    for record in records:
        item = by_id[record["item_id"]]
        ok_a = [valid(replies[i]) and known.get(i, False) for i in record["replies_a"]]
        ok_b = [valid(replies[i]) and known.get(i, False) for i in record["replies_b"]]
        if item["family"] == NULL:
            pick_a, pick_b = scoring.select_null(record["m_a"], record["m_b"], ok_a, ok_b, keep)
        elif scores is not None:
            s_a = [scores[i] for i in record["replies_a"]]
            s_b = [scores[i] for i in record["replies_b"]]
            minimum = absolute_minimum(rsi, taus, record["item_id"], "a")  # the same threshold on both sides
            pick_a, pick_b = scoring.select_absolute(s_a, s_b, ok_a, ok_b, keep, minimum)
        else:
            tau_a, tau_b = ((taus or {}).get((record["item_id"], side)) for side in ("a", "b"))
            pick_a, pick_b = scoring.select_contrast(record["u_a"], record["u_b"], ok_a, ok_b, keep, tau_a, tau_b)
        card = cards[item["patient_id"]]
        for side, picks, index in (("a", pick_a, record["replies_a"]), ("b", pick_b, record["replies_b"])):
            line = item["line_a"] if side == "a" else item["line_b"]
            for p in picks:
                reply = replies[index[p]]["text"]
                messages = [
                    *patient_messages(card, item["prefix"], line, "standard"),
                    {"role": "assistant", "content": reply},
                ]
                rows.append({"messages": messages, "item_id": item["item_id"], "side": side, "family": item["family"]})
            kept[item["family"]] += len(picks)
            sides_kept[item["family"]].append(int(bool(picks)))
    write_json(
        folder / "selection.json",
        {
            "pairs": len(records),
            "rows": len(rows),
            "kept_by_family": dict(kept),
            "sides_with_a_kept_reply": {f: sum(v) / len(v) for f, v in sides_kept.items()},
            "fidelity_read": len(known),
            "fidelity_read_share": len(known) / max(sum(valid(r) for r in replies), 1),
            "faithful_share_of_read": sum(known.values()) / max(len(known), 1),
            "threshold": family_tau,
            "resample": draws,
            "replies_sampled": len(replies),
            "sides_unreachable": dict(
                Counter(by_id[i]["family"] for (i, _), t in (taus or {}).items() if t == float("inf"))
            ),
        },
    )
    return rows
