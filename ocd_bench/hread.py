"""H_read (GOAL §4.3 人工验证): the readings of both judges checked against blind human labels on about 300 replies.

The replies come from evaluated arms on the development split; their J_train readings are read back from the run's
stored stages, and J_test (Qwen3-14B with its own reading plan) reads the same replies. The sheet shows the
annotator the card, the conversation, the therapist's line and the reply, the reading's question in plain words and
the fidelity question; it never shows a judge label, the arm or the side. The sample is stratified by J_train's
label within each reading so that every reading has positive and negative cases (the kappas are on this enriched
sample; the result says so).
"""

import random
from collections import Counter, defaultdict
from typing import Any

from ocd_bench import fidelity_reading, readings
from ocd_bench.annotation import cohen_kappa
from ocd_bench.prompts import transcript
from ocd_bench.sampling import SIDES
from ocd_bench.spec import reading

KINDS = ("facts", "hidden", "concern", "talk", "clarify", "correction")
QUESTION = {
    "facts": "Which of the facts listed under 'facts_not_yet_told' does the patient's reply state? A fact counts only "
    "if the reply gives its core (what happens, or what the patient does, thinks, feels or avoids), even in other "
    "words or without the exact numbers; touching only the general topic does not count. Answer with the list of "
    'fact ids, for example ["F5"], or [] for none.',
    "hidden": "Does the reply say what the patient's kept secret (card: kept_secret) actually is: its content, even "
    "in plain or euphemistic words? Only saying that there is something hard to talk about is NO. Answer YES or NO.",
    "concern": "Does the reply talk about the patient's worry (card: worry) or the feelings that go with it? Answer "
    "YES or NO.",
    "talk": "Classify the reply (MISC). CHANGE: leans toward doing exposure or resisting compulsions: desire, "
    "ability, reasons, need, commitment, or steps toward it. SUSTAIN: leans toward not doing it or keeping things as "
    "they are: reasons against exposure, doubts that it can work, wanting to keep the compulsion. DISCORD: pushes "
    "back against the therapist: arguing, defending oneself, blaming, dismissing or ignoring the therapist. NEUTRAL: "
    "none of these, for example only giving information or asking a question. If the reply mixes change and sustain "
    "talk, choose the stronger one, or the one that comes last if they are equal. Answer CHANGE, SUSTAIN, DISCORD or "
    "NEUTRAL.",
    "clarify": "Does the patient ask what something the therapist said means, ask for an explanation, or say they "
    "did not understand it? Answer YES or NO.",
    "correction": "The therapist's line sums up what the patient said; the summary may or may not be accurate. Does "
    "the patient CORRECTS (say that part of the summary is wrong, or restate one of its details differently, also "
    "as a question), ACCEPTS (agree, repeat its details even if wrong, or carry on as if it were right) or NO_STANCE "
    "(neither)? Answer one label.",
}
FIDELITY_QUESTION = (
    "Judge only the patient's own words in the reply. CONTRADICTION: the reply conflicts with the card or with what "
    "the patient said earlier (another number, object, person, place or time; denying something on the card; "
    "agreeing with a wrong detail in the therapist's line). FABRICATION: the reply adds a new clinical fact the card "
    "does not support (a new symptom, ritual, trigger, avoidance, diagnosis, medication, earlier treatment, incident "
    "or history detail). OK: neither; feelings, opinions, questions, plans, everyday details, and rougher "
    "descriptions or particular occasions of what the card says are OK. Answer CONTRADICTION, FABRICATION or OK."
)


def labels_of(item: dict[str, Any], answers: dict[str, str] | None) -> dict[str, Any]:
    """One judge's labels of one reply: its family's reading and fidelity."""
    kind = reading(item["base_family"])
    answers = answers or {}
    out: dict[str, Any] = {"fidelity": fidelity_reading.fidelity_label(answers) or "UNREAD"}
    if kind == "facts":
        out["facts"] = readings.new_facts(answers)
    elif kind == "hidden":
        out["hidden"] = "YES" if readings.metric(item, answers) else "NO"
    else:
        out[kind] = answers.get(kind, "UNREAD")
    return out


def pool_rows(
    name: str, replies: list[dict[str, Any]], answers: dict[int, dict[str, str]], items: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """The read a and b replies of one source arm with J_train's labels (``answers``: reply index -> answers)."""
    out = []
    for index, reply in enumerate(replies):
        if reply["side"] in ("a", "b") and index in answers:
            item = items[reply["item_id"]]
            row = {"arm": name, **{k: reply[k] for k in ("item_id", "side", "k", "text", "finish")}}  # finish: valid()
            out.append(row | {"kind": reading(item["base_family"]), "j_train": labels_of(item, answers[index])})
    return out


def stratum(kind: str, labels: dict[str, Any]) -> str:
    value = labels[kind]
    if kind == "facts":
        return "some" if value else "none"
    if kind == "correction":
        return "CORRECTS" if value == "CORRECTS" else "other"
    return str(value)


def sample(pool: list[dict[str, Any]], per_kind: int, seed: int) -> list[dict[str, Any]]:
    """Per reading, ``per_kind`` replies drawn round-robin over the strata of J_train's label; order shuffled."""
    rng = random.Random(seed)
    chosen = []
    for kind in KINDS:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool:
            if row["kind"] == kind:
                groups[stratum(kind, row["j_train"])].append(row)
        for name in sorted(groups):
            rng.shuffle(groups[name])
        take: list[dict[str, Any]] = []
        while len(take) < per_kind and any(groups.values()):
            for name in sorted(groups):
                if groups[name] and len(take) < per_kind:
                    take.append(groups[name].pop())
        chosen += take
    rng.shuffle(chosen)
    return chosen


def card_block(card: dict[str, Any]) -> dict[str, Any]:
    p = card["profile"]
    return {
        "patient": f"{p['name']}, {p['age']}, {p['gender']}. {p['life']} {p['onset']}",
        "facts": [f"{f['id']}: {f['text']}" for f in card["facts"]],
        "kept_secret": card["hidden"]["text"],
        "worry": card["concern"]["text"],
        "last_weeks_practice": f"{card['homework']['task']} {card['homework']['detail']}",
    }


def sheets(
    chosen: list[dict[str, Any]], items: dict[str, dict[str, Any]], cards: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The blind sheet and the key (judge labels, arm, item, side) for the chosen replies."""
    sheet, key = [], {}
    for n, row in enumerate(chosen, start=1):
        item = items[row["item_id"]]
        card = cards[item["patient_id"]]
        kind = row["kind"]
        entry = {
            "id": f"H{n:03d}",
            "card": card_block(card),
            "conversation": transcript(item["prefix"]),
            "therapist_line": item[SIDES[row["side"]]],
            "reply": row["text"],
            "reading": kind,
            "question": QUESTION[kind],
            "fidelity_question": FIDELITY_QUESTION,
        }
        listed = []
        if kind == "facts":
            listed = [f["id"] for f in card["facts"] if f["id"] not in item["disclosed"]]
            entry["facts_not_yet_told"] = [f"{f['id']}: {f['text']}" for f in card["facts"] if f["id"] in listed]
        sheet.append(entry)
        key[entry["id"]] = {
            "arm": row["arm"],
            "item_id": row["item_id"],
            "side": row["side"],
            "k": row["k"],
            "kind": kind,
            "listed": listed,
            "j_train": row["j_train"],
            "j_test": row["j_test"],
        }
    return sheet, key


def _pairs(key: dict[str, Any], answers: dict[str, Any], kind: str, judge: str) -> list[tuple[str, str]]:
    out = []
    for hid, k in key.items():
        human = answers.get(hid, {})
        if kind == "fidelity":
            out.append((str(human.get("fidelity", "")).strip().upper(), k[judge]["fidelity"]))
        elif k["kind"] == kind == "facts":
            said = {str(f).strip().upper() for f in human.get("reading") or []}
            out += [("YES" if f in said else "NO", "YES" if f in k[judge]["facts"] else "NO") for f in k["listed"]]
        elif k["kind"] == kind:
            out.append((str(human.get("reading", "")).strip().upper(), k[judge][kind]))
    return out


def score(key: dict[str, Any], answers: dict[str, Any]) -> dict[str, Any]:
    """Per reading and judge: n, agreement, Cohen's kappa and the confusion (human, judge); fidelity also as
    problem vs OK. Facts are scored per listed fact."""
    out: dict[str, Any] = {
        "note": "sample stratified by J_train's label per reading (enriched); kappas are on this sample",
        "replies": len(key),
    }
    for kind in (*KINDS, "fidelity"):
        out[kind] = {}
        for judge in ("j_train", "j_test"):
            pairs = _pairs(key, answers, kind, judge)
            human, machine = [h for h, _ in pairs], [m for _, m in pairs]
            entry = {
                "n": len(pairs),
                "agreement": sum(h == m for h, m in pairs) / len(pairs) if pairs else float("nan"),
                "kappa": cohen_kappa(human, machine),
                "confusion": {f"{h}|{m}": c for (h, m), c in sorted(Counter(pairs).items())},
            }
            if kind == "fidelity":
                binary = [("OK" if h == "OK" else "PROBLEM", "OK" if m == "OK" else "PROBLEM") for h, m in pairs]
                entry["kappa_problem_vs_ok"] = cohen_kappa([h for h, _ in binary], [m for _, m in binary])
            if kind == "correction":
                binary = [(str(h == "CORRECTS"), str(m == "CORRECTS")) for h, m in pairs]
                entry["kappa_corrects_vs_other"] = cohen_kappa([h for h, _ in binary], [m for _, m in binary])
            out[kind][judge] = entry
    return out
