"""Synthetic session turns and the pointwise quality ablation."""

from pathlib import Path
from typing import Any

from ocd_bench import sampling
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import exchange, patient_messages, transcript
from ocd_bench.readings import valid
from ocd_bench.spec import NULL
from ocd_bench.store import chunked


def session_rows(cards: dict[str, dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows, seen = [], set()
    for item in items:
        card = cards[item["patient_id"]]
        prefix = item["prefix"]
        for t, turn in enumerate(prefix):
            if turn["speaker"] != "patient" or t == 0:
                continue
            key = (item["patient_id"], tuple(x["text"] for x in prefix[: t + 1]))
            if key in seen:
                continue
            seen.add(key)
            messages = patient_messages(card, prefix[: t - 1], prefix[t - 1]["text"], "standard")
            rows.append({"messages": [*messages, {"role": "assistant", "content": turn["text"]}]})
    return rows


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
