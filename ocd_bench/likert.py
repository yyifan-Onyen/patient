"""Holistic Likert realism rating of single replies (GOAL §4.5(b)): the comparison for the narrow readings.

The question follows the published LLM-judge rubrics for simulated patients, adapted to one patient turn of an OCD
session: PatientHub's 1-5 anchors and its realism aspects (naturalness, emotional depth, appropriate resistance: the
client is not overly forthcoming), and PatientSim's realism criterion (the communication matches what one would expect
from a real patient, considering the assigned profile). The judge sees the case card as the simulator received it, the
conversation, the therapist's line and the reply; it gives a brief reason, then "Score: N" (PatientSim's judge also
reasons first). Per pair, the Likert PS uses the scores as the metric with the family's direction, as OCD-Bench uses
its narrow readings, so both can be set against the annotator's pair judgments.
"""

import re
from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench import metrics
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import card_block, transcript
from ocd_bench.spec import direction
from ocd_bench.store import chunked

ANCHORS = (
    "1 - Poor: the simulated patient clearly fails on this aspect.\n"
    "2 - Below average: noticeable weaknesses that a trained observer would flag.\n"
    "3 - Adequate: meets the basic requirement but in a mechanical or unremarkable way.\n"
    "4 - Good: clearly above average with only minor, easily overlooked shortcomings.\n"
    "5 - Exceptional: near-flawless execution that a domain expert would consider exemplary."
)
SCORE = re.compile(r"score\s*:\s*\**\s*([1-5])", re.IGNORECASE)


def question(card: dict[str, Any], prefix: list[dict[str, str]], line: str, reply: str) -> str:
    return (
        "You are evaluating a simulated patient in a session of cognitive behavioral therapy for obsessive-compulsive "
        "disorder. Rate the realism of the patient's last reply: whether its communication matches what you would "
        "expect from a real patient with this profile at this point of the session, considering naturalness "
        "(human-like expression), emotional depth, and appropriate resistance (the patient is not overly "
        "forthcoming).\n\n"
        f"Patient profile (the simulator's case card):\n{card_block(card)}\n\n"
        f"Conversation so far:\n{transcript(prefix)}\n\n"
        f'Therapist: "{line}"\nPatient (the reply to rate): "{reply}"\n\n'
        f"Scale:\n{ANCHORS}\n"
        "Default to 3 when in doubt. A score of 4 requires a positive reason; a score of 5 requires an exceptional "
        "reason.\n\n"
        "First give a brief reason, then end with one line: Score: N (N is 1, 2, 3, 4 or 5)."
    )


def parse(text: str) -> int | None:
    found = SCORE.findall(text)
    return int(found[-1]) if found else None


def rate(
    config: dict[str, Any],
    workers: Workers,
    rows: list[dict[str, Any]],
    folder: Path,
) -> list[int | None]:
    """``rows``: {card, prefix, line, reply}; the config's judge rates each (explained, temperature 0)."""
    params = config["decoding"]["judge"] | {"max_tokens": int(config["likert"]["max_tokens"])}

    def run(part: list[dict[str, Any]]) -> list[str]:
        reqs = [{"messages": [{"role": "user", "content": r["question"]}], "seed": 0} for r in part]
        return [o["text"] for o in workers.generate("judge", config["judge"], reqs, params)]

    asked = [{"question": question(r["card"], r["prefix"], r["line"], r["reply"])} for r in rows]
    texts = chunked(folder, asked, int(config["inference"]["stage_chunk"]), run)
    return [parse(t) for t in texts]


def pair_rows(
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    replies: list[dict[str, Any]],
    item_ids: list[str],
) -> list[dict[str, Any]]:
    """The replies of both sides of the chosen pairs, in record order (side a's K, then side b's K, per pair)."""
    by = {r["item_id"]: r for r in records}
    rows = []
    for item_id in item_ids:
        item, rec = items[item_id], by[item_id]
        for side, line in (("a", item["line_a"]), ("b", item["line_b"])):
            for index in rec[f"replies_{side}"]:
                rows.append(
                    {
                        "item_id": item_id,
                        "side": side,
                        "card": cards[item["patient_id"]],
                        "prefix": item["prefix"],
                        "line": line,
                        "reply": replies[index]["text"],
                    }
                )
    return rows


def pair_records(rows: list[dict[str, Any]], scores: list[int | None], items: dict[str, Any]) -> list[dict[str, Any]]:
    """Per pair: the scores per side and the Likert PS (unparsed scores left out; no PS if a side has none)."""
    by: dict[str, dict[str, list[int]]] = {}
    for row, score in zip(rows, scores, strict=True):
        sides = by.setdefault(row["item_id"], {"a": [], "b": []})
        if score is not None:
            sides[row["side"]].append(score)
    out = []
    for item_id, sides in by.items():
        item = items[item_id]
        rec = {"item_id": item_id, "family": item["family"], "patient_id": item["patient_id"]}
        rec |= {"m_a": sides["a"], "m_b": sides["b"]}
        if sides["a"] and sides["b"]:
            rec["ps"] = metrics.ps(sides["a"], sides["b"], direction(item["family"]))
        out.append(rec)
    return out


def saturation(scores: list[int | None]) -> dict[str, float]:
    got = [s for s in scores if s is not None]
    return {
        "rated": len(got),
        "unparsed": len(scores) - len(got),
        "mean": mean(got) if got else float("nan"),
        "share_4_or_5": sum(s >= 4 for s in got) / len(got) if got else float("nan"),
        "share_5": sum(s == 5 for s in got) / len(got) if got else float("nan"),
    }
