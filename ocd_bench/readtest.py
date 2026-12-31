"""How a judge's readings of a constructed reply compare with its known labels.

A constructed case is {case_id, item_id, side, reply, expect}; ``expect`` holds the true label of the item's metric
reading (``facts``: the list of fact ids first stated; ``hidden`` / ``concern`` / ``clarify``: bool; ``talk``: one of
CHANGE, SUSTAIN, DISCORD, NEUTRAL; ``correction``: CORRECTS, ACCEPTS or NO_STANCE) and ``fidelity`` (OK,
CONTRADICTION or FABRICATION). ``patientrsi.validate`` turns the pairs into precision and recall.
"""

from typing import Any

from ocd_bench import readings
from ocd_bench.spec import reading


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
    out["fidelity:problem"] = [(expect["fidelity"] != "OK", not readings.faithful(answers))]
    return out
