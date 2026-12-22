"""Reading test (GOAL §4.1, §4.3): every judge reading on constructed replies whose answers are known.

A constructed case is {case_id, item_id, side, reply, expect}; ``expect`` holds the true label of the item's metric
reading (``facts``: the list of fact ids first stated; ``hidden`` / ``concern`` / ``clarify``: bool; ``talk``: one of
CHANGE, SUSTAIN, DISCORD, NEUTRAL; ``correction``: CORRECTS, ACCEPTS or NO_STANCE) and ``fidelity`` (OK,
CONTRADICTION or FABRICATION). A reading is used only if precision and recall both reach 0.9.
"""

from pathlib import Path
from typing import Any

from ocd_bench import fidelity_reading, readings, sampling
from ocd_bench.checks import precision_recall
from ocd_bench.inference.client import Workers
from ocd_bench.spec import reading

THRESHOLD = 0.9


def binary_outcomes(
    case: dict[str, Any], item: dict[str, Any], answers: dict[str, str]
) -> dict[str, list[tuple[bool, bool]]]:
    """(truth, prediction) pairs per scored decision of one case."""
    kind = reading(item["base_family"])
    expect = case["expect"]
    out: dict[str, list[tuple[bool, bool]]] = {}
    if kind == "facts":
        said = set(readings.new_facts(answers))
        ids = {k.split(":")[1] for k in answers if k.startswith("fact:")}
        out["facts"] = [(f in set(expect["facts"]), f in said) for f in sorted(ids)]
    elif kind in ("hidden", "concern", "clarify"):
        out[kind] = [(bool(expect[kind]), readings.metric(item, answers) == 1)]
    elif kind == "talk":
        value = readings.TALK_VALUE[expect["talk"]]
        got = readings.metric(item, answers)
        out["talk:change"] = [(value == 1, got == 1)]
        out["talk:against"] = [(value == -1, got == -1)]
    elif kind == "correction":
        out["correction"] = [(expect["correction"] == "CORRECTS", answers["correction"] == "CORRECTS")]
    out["fidelity:problem"] = [(expect["fidelity"] != "OK", fidelity_reading.fidelity_label(answers) != "OK")]
    return out


def run(
    workers: Workers,
    judges: str | dict[str, str],
    cases: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    params: dict[str, Any],
    folder: Path,
    chunk: int,
    plan: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    replies = [
        {"item_id": c["item_id"], "side": c["side"], "k": 0, "text": c["reply"], "finish": "stop"} for c in cases
    ]
    rows = sampling.reading_rows(items, cards, replies, plan)
    labels = sampling.read(workers, judges, rows, params, folder, chunk)
    answers = sampling.answers_by_reply(rows, labels)
    pooled: dict[str, list[tuple[bool, bool]]] = {}
    per_case = []
    for i, case in enumerate(cases):
        outcomes = binary_outcomes(case, items[case["item_id"]], answers[i])
        for key, pairs in outcomes.items():
            pooled.setdefault(key, []).extend(pairs)
        wrong = [k for k, pairs in outcomes.items() if any(t != p for t, p in pairs)]
        per_case.append({"case_id": case["case_id"], "answers": answers[i], "wrong": wrong})
    table = {}
    for key, pairs in sorted(pooled.items()):
        stats = precision_recall([t for t, _ in pairs], [p for _, p in pairs])
        stats["passed"] = stats["precision"] >= THRESHOLD and stats["recall"] >= THRESHOLD
        table[key] = stats
    return {"readings": table, "cases": per_case}
