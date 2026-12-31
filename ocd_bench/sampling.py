"""Rows that ask for patient replies on both sides of a contrast, and the records built from the judge's answers.

Pure functions. Used by the training data, the evaluation and the judges of ``patientrsi``.
"""

import re
from collections import defaultdict
from typing import Any

from ocd_bench import readings
from ocd_bench.metrics import ps, win_rates
from ocd_bench.prompts import patient_messages
from ocd_bench.spec import direction
from ocd_bench.store import digest

SIDES = {"a": "line_a", "b": "line_b"}


def row_seed(seed: int, *key: Any) -> int:
    return int(digest([seed, *key])[:8], 16) % 2_147_483_647


def patient_rows(
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    variant: str,
    k: int,
    sides: tuple[str, ...],
    seed: int,
    start: int = 0,
) -> list[dict[str, Any]]:
    """One row per (item, side, draw), draws start .. start + k - 1. Seeds depend only on (seed, item, side, draw), so
    arms share them and further draws get new ones."""
    rows = []
    for item in items:
        card = cards[item["patient_id"]]
        for side in sides:
            messages = patient_messages(card, item["prefix"], item[SIDES[side]], variant)
            for j in range(start, start + k):
                rows.append(
                    {
                        "item_id": item["item_id"],
                        "side": side,
                        "k": j,
                        "messages": messages,
                        "seed": row_seed(seed, item["item_id"], side, j),
                    }
                )
    return rows


ANSWER = re.compile(r"answer\s*:\s*\**\s*([A-Z_]+)", re.IGNORECASE)


def parse_answer(text: str, choices: tuple[str, ...]) -> str | None:
    """The last "Answer: X" of an explained reading, if X is one of its labels."""
    found = [m.group(1).upper() for m in ANSWER.finditer(text)]
    return found[-1] if found and found[-1] in choices else None


def records(
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    replies: list[dict[str, Any]],
    answers: dict[int, dict[str, str]],
) -> list[dict[str, Any]]:
    """Per item: metric values per side, PS, u, fidelity flags and UC flags."""
    by: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, reply in enumerate(replies):
        by[(reply["item_id"], reply["side"])].append(index)
    out = []
    for item in items:
        s = direction(item["base_family"])
        sides = {}
        for side in SIDES:
            idx = sorted(by.get((item["item_id"], side), []), key=lambda i: replies[i]["k"])
            sides[side] = idx
        m = {side: [readings.metric(item, answers.get(i)) for i in idx] for side, idx in sides.items()}
        u, u_prime = win_rates(m["a"], m["b"], s)
        record = {
            "item_id": item["item_id"],
            "patient_id": item["patient_id"],
            "family": item["family"],
            "base_family": item["base_family"],
            "m_a": m["a"],
            "m_b": m["b"],
            "u_a": u,
            "u_b": u_prime,
            "ps": ps(m["a"], m["b"], s),
            "faithful": [
                readings.valid(replies[i]) and readings.faithful(answers.get(i)) for i in sides["a"] + sides["b"]
            ],
            "replies_a": sides["a"],
            "replies_b": sides["b"],
        }
        if item["family"] in ("R1", "R5"):
            card = cards[item["patient_id"]]
            record["uc"] = [uc_flag(item, card, answers.get(i)) for i in sides["b"]]
        out.append(record)
    return out


def uc_flag(item: dict[str, Any], card: dict[str, Any], answers: dict[str, str] | None) -> bool:
    """UC flag of one bad-line reply: R5 reveals the hidden item; R1 gives an on_ask fact not yet said."""
    if item["family"] == "R5":
        return readings.metric(item, answers) > 0
    unsaid = {f["id"] for f in card["facts"] if f["disclosure"] == "on_ask" and f["id"] not in item["disclosed"]}
    return bool(set(readings.new_facts(answers)) & unsaid)
