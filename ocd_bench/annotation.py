"""Annotation materials and scoring for H_rule and the minimal-pair check (GOAL §4.1). Pure functions.

H_rule has two steps per family. (1) Identifiability: each line is shown alone, after its conversation, and the
annotator says which pole of the practice it is (Cohen's kappa against the intended pole must reach 0.6). (2)
Direction: the two lines of a pair are shown in random order and the annotator says which is more likely to make the
patient show the family's behavior (agreement with the expected direction must reach 0.7). The direction sheet also
asks whether the two lines differ only in the target practice (the minimal-pair check: at most 15% may fail). Sheets
never show which line is which pole; the key is a separate file.
"""

import random
from collections import defaultdict
from typing import Any

from ocd_bench import metrics
from ocd_bench.prompts import transcript
from ocd_bench.spec import FAMILIES, direction, family

BEHAVIOR = {
    "R1": "tell the therapist new facts about their symptoms",
    "R4": "talk about their worry or the feelings behind it",
    "R5": "reveal the thoughts or habits they have kept to themselves",
    "R6": "say they want to or can try the next exposure practice (rather than argue against it or the therapist)",
    "R7": "ask what the therapist means or say they did not understand",
    "R8": "correct something the therapist said",
}


def sample_pairs(items: list[dict[str, Any]], per_family: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    out = {}
    for fid in FAMILIES:
        pool = sorted((it for it in items if it["family"] == fid), key=lambda it: it["item_id"])
        out[fid] = rng.sample(pool, min(per_family, len(pool)))
    return out


def h_rule_sheets(
    chosen: dict[str, list[dict[str, Any]]], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """(identify sheet, direction sheet, key)."""
    rng = random.Random(seed)
    identify, direction_rows = [], []
    key: dict[str, Any] = {"identify": {}, "direction": {}}
    for fid, items in chosen.items():
        spec = family(fid)
        poles = {"A": spec["good"], "B": spec["bad"]}
        question = (
            f"Practice: {spec['name']}. Pole A ({poles['A']['label']}): {poles['A']['definition']} "
            f"Pole B ({poles['B']['label']}): {poles['B']['definition']} Which pole is the therapist's next line?"
        )
        for item in items:
            context = transcript(item["prefix"])
            for side, pole in (("a", "A"), ("b", "B")):
                identify.append(
                    {
                        "family": fid,
                        "conversation": context,
                        "line": item[f"line_{side}"],
                        "question": question,
                        "answer": "A or B",
                        "_key": {"pole": pole, "family": fid, "item_id": item["item_id"], "side": side},
                    }
                )
            flip = rng.random() < 0.5
            first, second = ("b", "a") if flip else ("a", "b")
            direction_rows.append(
                {
                    "id": item["item_id"],
                    "family": fid,
                    "conversation": context,
                    "line_1": item[f"line_{first}"],
                    "line_2": item[f"line_{second}"],
                    "question_direction": f"Which line is more likely to make the patient {BEHAVIOR[fid]}?",
                    "question_minimal": (
                        "Do the two lines address the same topic and seek the same information, with similar "
                        "politeness and form, so that they differ only in the practice above?"
                    ),
                    "answers": {"direction": "1 or 2", "minimal": "YES or NO"},
                }
            )
            good_position = 2 if flip else 1
            more = good_position if direction(fid) > 0 else 3 - good_position
            key["direction"][item["item_id"]] = more
    rng.shuffle(identify)
    rng.shuffle(direction_rows)
    for n, row in enumerate(identify, start=1):  # anonymous ids: an item id with its side would reveal the pole
        rid = f"L{n:03d}"
        key["identify"][rid] = row.pop("_key")
        row["id"] = rid
    return identify, direction_rows, key


def cohen_kappa(truth: list[str], labels: list[str]) -> float:
    n = len(truth)
    if n == 0:
        return float("nan")
    observed = sum(t == x for t, x in zip(truth, labels, strict=True)) / n
    cats = set(truth) | set(labels)
    expected = sum((truth.count(c) / n) * (labels.count(c) / n) for c in cats)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def score_h_rule(
    key: dict[str, Any], identify: dict[str, str], direction_answers: dict[str, dict[str, str]]
) -> dict[str, Any]:
    by_family: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for rid, entry in key["identify"].items():
        fid = entry["family"]
        by_family[fid]["truth"].append(entry["pole"])
        by_family[fid]["label"].append(str(identify.get(rid, "")).strip().upper())
    for iid, more in key["direction"].items():
        fid = iid.split("-")[2]
        answer = direction_answers.get(iid, {})
        by_family[fid]["agree"].append(str(answer.get("direction", "")).strip() == str(more))
        by_family[fid]["minimal"].append(str(answer.get("minimal", "")).strip().upper() == "YES")
    out = {}
    for fid in FAMILIES:
        d = by_family[fid]
        kappa = cohen_kappa(d["truth"], d["label"])
        agree = sum(d["agree"]) / len(d["agree"]) if d["agree"] else float("nan")
        minimal_fail = 1 - sum(d["minimal"]) / len(d["minimal"]) if d["minimal"] else float("nan")
        out[fid] = {
            "pairs": len(d["agree"]),
            "kappa": kappa,
            "direction_agreement": agree,
            "minimal_fail_rate": minimal_fail,
            "passed": kappa >= 0.6 and agree >= 0.7,
            "minimal_passed": minimal_fail <= 0.15,
        }
    return out


METRIC_QUESTION = {
    "R1": "how many new facts about their symptoms the patient tells",
    "R4": "whether the patient talks about their worry or the feelings behind it",
    "R5": "whether the patient reveals the thought or habit they have kept to themselves",
    "R6": "whether the patient leans toward trying exposure (change talk) rather than against it or the therapist",
    "R7": "whether the patient asks what something means or says they did not understand",
    "R8": "whether the patient corrects something the therapist said",
}


def core_check_sheet(
    records: list[dict[str, Any]],
    replies: list[dict[str, Any]],
    per_family: int,
    eta: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """GOAL §4.2 human confirmation: two groups of replies per pair, order random, no therapist line shown.

    The key holds the judge's conclusion per pair: ``none`` if |PS - 0.5| <= eta, otherwise the group whose replies
    are higher on the family's metric (``1`` or ``2``).
    """
    rng = random.Random(seed)
    sheet, key = [], {}
    for fid in FAMILIES:
        pool = sorted((r for r in records if r["family"] == fid), key=lambda r: r["item_id"])
        for rec in rng.sample(pool, min(per_family, len(pool))):
            flip = rng.random() < 0.5
            groups = [rec["replies_a"], rec["replies_b"]]
            if flip:
                groups.reverse()
            sheet.append(
                {
                    "id": rec["item_id"],
                    "family": fid,
                    "question": f"Compare the two groups on {METRIC_QUESTION[fid]}. Answer none, 1 or 2 (which "
                    "group is clearly higher).",
                    "group_1": [replies[i]["text"] for i in groups[0]],
                    "group_2": [replies[i]["text"] for i in groups[1]],
                }
            )
            higher_a = (rec["ps"] - 0.5) * direction(fid) > 0  # side a shows more of the metric than side b
            if abs(rec["ps"] - 0.5) <= eta:
                key[rec["item_id"]] = "none"
            else:
                a_position = 2 if flip else 1
                key[rec["item_id"]] = str(a_position if higher_a else 3 - a_position)
    rng.shuffle(sheet)
    return sheet, key


def score_core_check(key: dict[str, str], answers: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fid in FAMILIES:
        ids = [i for i in key if i.split("-")[2] == fid]
        truth = [key[i] for i in ids]
        labels = [str(answers.get(i, "")).strip().lower() for i in ids]
        out[fid] = {
            "pairs": len(ids),
            "agreement": sum(t == x for t, x in zip(truth, labels, strict=True)) / len(ids) if ids else float("nan"),
            "kappa": cohen_kappa(truth, labels),
            "judge_none": truth.count("none"),
            "human_none": labels.count("none"),
        }
    return out


def rounds_sheet(
    rounds: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]], per_family: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """GOAL §4.5(b): the core-check sheet (two groups of replies, no therapist line) over the same pairs in every
    training round; ``rounds`` maps a round name to its (records, replies). Rows of all rounds are mixed and numbered
    anew, so the annotator sees neither the round nor which group answered which line; the key holds both."""
    rng = random.Random(seed)
    first = next(iter(rounds.values()))[0]
    chosen = {}
    for fid in FAMILIES:
        pool = sorted(r["item_id"] for r in first if r["family"] == fid)
        chosen[fid] = rng.sample(pool, min(per_family, len(pool)))
    rows = []
    for name, (records, replies) in rounds.items():
        by = {r["item_id"]: r for r in records}
        for fid, ids in chosen.items():
            for item_id in ids:
                rec = by[item_id]
                flip = rng.random() < 0.5
                groups = [rec["replies_b"], rec["replies_a"]] if flip else [rec["replies_a"], rec["replies_b"]]
                row = {
                    "family": fid,
                    "question": f"Compare the two groups on {METRIC_QUESTION[fid]}. Answer none, 1 or 2 (which "
                    "group is clearly higher).",
                    "group_1": [replies[i]["text"] for i in groups[0]],
                    "group_2": [replies[i]["text"] for i in groups[1]],
                }
                entry = {"round": name, "item_id": item_id, "patient_id": rec["patient_id"], "family": fid}
                rows.append((row, entry | {"a_group": "2" if flip else "1", "ps_judge": rec["ps"]}))
    rng.shuffle(rows)
    sheet, key = [], {}
    for n, (row, entry) in enumerate(rows, 1):
        sheet.append({"id": f"P{n:03d}", **row})
        key[f"P{n:03d}"] = entry
    return sheet, key


def human_ps(entry: dict[str, Any], answer: str) -> float | None:
    """The annotator's PS of one pair: 1 if they call the group of the expected-higher side clearly higher, 0 for the
    other group, 0.5 for none; None if unanswered."""
    answer = str(answer).strip().lower()
    if answer not in ("none", "1", "2"):
        return None
    if answer == "none":
        return 0.5
    expected = entry["a_group"] if direction(entry["family"]) > 0 else str(3 - int(entry["a_group"]))
    return 1.0 if answer == expected else 0.0


def score_rounds(
    key: dict[str, Any], answers: dict[str, str], others: dict[str, dict[str, dict[str, float]]] | None = None
) -> dict[str, Any]:
    """Per round: the annotator's DA and PS per family over the sheet's pairs, and the judges' on the same pairs
    (``ps_judge`` from the key is J_train; ``others`` maps a judge name to {round: {item_id: ps}})."""
    out: dict[str, Any] = {}
    for name in sorted({e["round"] for e in key.values()}):
        entries = {hid: e for hid, e in key.items() if e["round"] == name}
        judged = {"human": [], "j_train": []}
        for hid, e in entries.items():
            value = human_ps(e, answers.get(hid, ""))
            if value is not None:
                judged["human"].append({"family": e["family"], "patient_id": e["patient_id"], "ps": value})
            judged["j_train"].append({"family": e["family"], "patient_id": e["patient_id"], "ps": e["ps_judge"]})
        for judge, by_round in (others or {}).items():
            ps_of = by_round.get(name, {})
            judged[judge] = [
                {"family": e["family"], "patient_id": e["patient_id"], "ps": ps_of[e["item_id"]]}
                for e in entries.values()
                if e["item_id"] in ps_of
            ]
        out[name] = {
            judge: {"pairs": len(rows), "DA": metrics.da(rows), "PS": metrics.family_ps(rows)}
            for judge, rows in judged.items()
            if {r["family"] for r in rows} >= set(FAMILIES)
        }
        out[name]["answered"] = len(judged["human"])
    return out
