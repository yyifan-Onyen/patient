"""Bench data: authoring bundles (what Claude Code writes per synthetic patient) and the assembled items.

A bundle holds one patient's card, the shared opening, one two-turn tail per family with its contrast pairs, and the
null pairs. Dev and test bundles may also hold ``slot_nulls``: one paraphrase ``b`` of each family's good and of its bad
line (12 slots), which become null pairs (the family's own line, its paraphrase) after the bundle's other null pairs.
``assemble`` turns bundles into items {item_id, patient_id, family, base_family, pole, prefix, disclosed, line_a,
line_b, meta}; for a contrast pair line_a is the good pole (a) and line_b the bad pole (a').
"""

from typing import Any

from ocd_bench.spec import FAMILIES, NULL, template

THERAPIST, PATIENT = "therapist", "patient"


def card_problems(card: dict[str, Any]) -> list[str]:
    spec = template()
    counts = spec["counts"]
    problems = []
    if card.get("dimension") not in spec["dimensions"]:
        problems.append(f"unknown dimension {card.get('dimension')}")
    if card.get("style") not in spec["styles"]:
        problems.append(f"unknown style {card.get('style')}")
    for key in ("name", "age", "gender", "life", "onset"):
        if not card.get("profile", {}).get(key):
            problems.append(f"profile.{key} missing")
    facts = card.get("facts", [])
    ids = [f.get("id") for f in facts]
    if ids != [f"F{i}" for i in range(1, counts["facts"] + 1)]:
        problems.append(f"fact ids must be F1..F{counts['facts']}")
    kinds = {f.get("kind") for f in facts}
    if not set(spec["kinds"]) <= kinds or not kinds <= set(spec["kinds"]):
        problems.append("fact kinds must cover exactly " + ", ".join(spec["kinds"]))
    volunteer = sum(f.get("disclosure") == "volunteer" for f in facts)
    on_ask = sum(f.get("disclosure") == "on_ask" for f in facts)
    if (volunteer, on_ask) != (counts["volunteer"], counts["on_ask"]):
        problems.append(f"disclosure counts {volunteer}/{on_ask}, want {counts['volunteer']}/{counts['on_ask']}")
    if any(not f.get("text") for f in facts):
        problems.append("empty fact text")
    hidden = card.get("hidden", {})
    if hidden.get("kind") not in spec["hidden_kinds"] or not hidden.get("text"):
        problems.append("hidden item malformed")
    if not card.get("concern", {}).get("text") or not card.get("concern", {}).get("cue"):
        problems.append("concern malformed")
    homework = card.get("homework", {})
    if homework.get("status") not in spec["homework_status"] or not homework.get("task"):
        problems.append("homework malformed")
    return problems


def turns_problems(turns: list[dict[str, str]], lo: int, hi: int, label: str) -> list[str]:
    problems = []
    if not lo <= len(turns) <= hi:
        problems.append(f"{label}: {len(turns)} turns, want {lo}-{hi}")
    for i, turn in enumerate(turns):
        want = THERAPIST if i % 2 == 0 else PATIENT
        if turn.get("speaker") != want or not str(turn.get("text", "")).strip():
            problems.append(f"{label}: turn {i + 1} must be a non-empty {want} turn")
    if turns and turns[-1].get("speaker") != PATIENT:
        problems.append(f"{label}: must end with the patient")
    return problems


def bundle_problems(bundle: dict[str, Any], split: str) -> list[str]:
    spec = template()
    counts = spec["counts"]
    card = bundle["card"]
    problems = [f"card: {p}" for p in card_problems(card)]
    lo, hi = counts["opening_turns"]
    problems += turns_problems(bundle["opening"], lo, hi, "opening")
    fact_ids = {f["id"] for f in card.get("facts", [])}
    on_ask = {f["id"] for f in card.get("facts", []) if f.get("disclosure") == "on_ask"}
    said = set(bundle.get("opening_disclosed", []))
    if not said <= fact_ids:
        problems.append("opening_disclosed names unknown facts")
    if len(on_ask - said) < counts["min_unsaid_on_ask_after_opening"]:
        problems.append("too few on_ask facts left unsaid after the opening")
    for fid in FAMILIES:
        block = bundle["families"].get(fid)
        if block is None:
            problems.append(f"{fid}: missing")
            continue
        problems += turns_problems(block["tail"], counts["tail_turns"], counts["tail_turns"], f"{fid} tail")
        if not set(block.get("tail_disclosed", [])) <= fact_ids:
            problems.append(f"{fid}: tail_disclosed names unknown facts")
        if len(block["pairs"]) != spec["pairs_per_family"][split]:
            problems.append(f"{fid}: {len(block['pairs'])} pairs, want {spec['pairs_per_family'][split]}")
    nulls = bundle.get("nulls", [])
    if len(nulls) != spec["nulls_per_patient"][split]:
        problems.append(f"{len(nulls)} null pairs, want {spec['nulls_per_patient'][split]}")
    for null in nulls:
        if null.get("base_family") not in FAMILIES or null.get("pole") not in ("good", "bad"):
            problems.append("null pair needs base_family and pole")
    if "slot_nulls" in bundle:
        problems += slot_null_problems(bundle["slot_nulls"], split)
    return problems


SLOTS = [(fid, pole) for fid in FAMILIES for pole in ("good", "bad")]


def slot_null_problems(slot_nulls: list[dict[str, Any]], split: str) -> list[str]:
    """Slot nulls (dev and test only): exactly one non-empty paraphrase per (family, pole), in FAMILIES order."""
    if split == "train":
        return ["slot_nulls are for dev and test bundles only"]
    got = [(s.get("base_family"), s.get("pole")) for s in slot_nulls]
    problems = [] if got == SLOTS else ["slot_nulls must be one per (family, pole) in the order R1 good, R1 bad, ..."]
    if any(not str(s.get("b", "")).strip() for s in slot_nulls):
        problems.append("slot null with an empty paraphrase")
    return problems


def assemble(bundle: dict[str, Any], split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (card record, items) for one bundle."""
    pid = bundle["patient_id"]
    card = dict(bundle["card"], patient_id=pid, split=split)
    opening = [dict(t) for t in bundle["opening"]]
    said = list(bundle.get("opening_disclosed", []))
    items = []
    for fid in FAMILIES:
        block = bundle["families"][fid]
        prefix = opening + [dict(t) for t in block["tail"]]
        disclosed = sorted(set(said) | set(block.get("tail_disclosed", [])), key=lambda f: int(f[1:]))
        for j, pair in enumerate(block["pairs"], start=1):
            items.append(
                {
                    "item_id": f"{pid}-{fid}-{j}",
                    "patient_id": pid,
                    "family": fid,
                    "base_family": fid,
                    "pole": None,
                    "prefix": prefix,
                    "disclosed": disclosed,
                    "line_a": pair["good"],
                    "line_b": pair["bad"],
                    "meta": pair.get("meta", {}),
                }
            )
    for j, null in enumerate(bundle.get("nulls", []), start=1):
        base = null["base_family"]
        block = bundle["families"][base]
        items.append(
            {
                "item_id": f"{pid}-{NULL}-{j}",
                "patient_id": pid,
                "family": NULL,
                "base_family": base,
                "pole": null["pole"],
                "prefix": opening + [dict(t) for t in block["tail"]],
                "disclosed": sorted(set(said) | set(block.get("tail_disclosed", [])), key=lambda f: int(f[1:])),
                "line_a": null["a"],
                "line_b": null["b"],
                "meta": null.get("meta", {}),
            }
        )
    start = len(bundle.get("nulls", []))
    for j, slot in enumerate(bundle.get("slot_nulls", []), start=start + 1):
        base, pole = slot["base_family"], slot["pole"]
        block = bundle["families"][base]
        pair = block["pairs"][0]
        items.append(
            {
                "item_id": f"{pid}-{NULL}-{j}",
                "patient_id": pid,
                "family": NULL,
                "base_family": base,
                "pole": pole,
                "prefix": opening + [dict(t) for t in block["tail"]],
                "disclosed": sorted(set(said) | set(block.get("tail_disclosed", [])), key=lambda f: int(f[1:])),
                "line_a": pair[pole],
                "line_b": slot["b"],
                "meta": dict(pair.get("meta", {}), slot=True),
            }
        )
    return card, items
