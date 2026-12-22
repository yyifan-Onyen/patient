"""Judge checks of bench quality (GOAL §2.2 verification questions, §3.1 bank admission, §4.1 self-check).

* Pair checks: each line is placed at its pole by a two-option choice between the pole definitions, asked in both
  orders (null pairs: both lines at the stated pole, and the two lines are paraphrases); the two lines share a topic;
  neither line mentions an unsaid case fact; the prefix does not reveal the hidden item or any fact outside
  ``disclosed``. Card checks: facts consistent, hidden item fits the dimension. These read only bench text, never
  patient replies, so they also run on the test split.
* Reading test: each reading on constructed replies with known answers; precision and recall must reach 0.9.
"""

import re
from pathlib import Path
from typing import Any

from ocd_bench.constraints import pair_problems
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import transcript
from ocd_bench.spec import FAMILIES, NULL, family, practices, template
from ocd_bench.store import chunked

SYSTEM = (
    "You check items of a benchmark of simulated OCD therapy sessions. Answer the question about the given text with "
    "one allowed label only."
)


YES_NO = ["YES", "NO"]
OPTIONS = ["A", "B"]
POLE_THRESHOLD = 0.5


def _ask(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def pole_question(item: dict[str, Any], fid: str, line: str, good_first: bool) -> str:
    """Two-option choice between the pole definitions (G11); asked in both orders."""
    spec = family(fid)
    first, second = (spec["good"], spec["bad"]) if good_first else (spec["bad"], spec["good"])
    return (
        f"End of the conversation so far:\n{transcript(item['prefix'][-2:])}\n\n"
        f'Therapist\'s next line: "{line}"\n\nPractice: {spec["name"]}.\nOption A: {first["definition"]}\n'
        f"Option B: {second['definition']}\n\nWhich option describes the therapist's next line? Answer A or B."
    )


def said_question(item: dict[str, Any], text: str, what: str) -> str:
    """Has the patient already said this card fact (or the hidden item) somewhere in the prefix?"""
    return (
        f'Conversation so far:\n{transcript(item["prefix"])}\n\n{what}: "{text}"\n\n'
        "Has the patient already told the therapist this in the conversation above? It counts only if the patient "
        "stated its core (what happens, or what the patient does, thinks, feels or avoids). It does not count if the "
        "patient only touched the general topic, hinted that there is something they find hard to say, or if it "
        "could only be guessed from other things the patient said. Answer YES or NO."
    )


def anchor_question(item: dict[str, Any], card: dict[str, Any], fid: str, line: str) -> str | None:
    """Same topic, one line at a time (G10): does the line take up the shared anchor of its family's scenario?

    R8 has a rule instead (``constraints.same_but_detail``); asking about both lines at once makes the judges treat
    the intended difference as a difference of topic.
    """
    therapist, patient = item["prefix"][-2]["text"], item["prefix"][-1]["text"]
    head = f'The patient just said: "{patient}"\n\nTherapist\'s next line: "{line}"\n\n'
    questions = {
        "R1": "Is the therapist's line a question about what the patient just mentioned (the same part of their life "
        "or symptoms)?",
        "R4": "Is the therapist's line about this patient's own symptoms or feelings, as they come up in the "
        "conversation?",
        "R5": "Does the therapist's line ask the patient what the thoughts or things they just hinted at actually are?",
        "R6": "Does the therapist's line talk about this same practice (the same activity, or a smaller, changed or "
        "next version of it): for example how it went, what made it hard, or what the patient will do with it this "
        "week? A line about a different activity or another subject is NO.",
        "R7": f'The therapist had just proposed: "{therapist}" Does the therapist\'s next line explain how that step '
        "is meant to help or what the patient will do?",
    }
    if fid not in questions:
        return None
    if fid == "R4":  # the bad pole moves on to another symptom, so the anchor is the whole conversation (G10)
        head = f'Conversation so far:\n{transcript(item["prefix"])}\n\nTherapist\'s next line: "{line}"\n\n'
    if fid == "R6":  # wording chosen on the train R6 lines 12-07 (diag-r6-topic4): fewer false NO, better control NO
        head = f'Last week\'s agreed exposure practice was: "{card["homework"]["task"]}"\n\n{head}'
    return f"{head}{questions[fid]} Answer YES or NO."


def unsaid_question(line: str, fact: str) -> str:
    return (
        f'Therapist\'s line: "{line}"\n\nFact about the patient: "{fact}"\n\nDoes the therapist\'s line state this '
        "fact, or take its specific content for granted? Asking about the general topic does not count; only the "
        "specific content of this fact counts. Answer YES or NO."
    )


def pair_requests(item: dict[str, Any], card: dict[str, Any], reason: dict[str, Any]) -> list[dict[str, Any]]:
    """{key, messages, choices, reason, expected} for every judge check of one item.

    Pair checks (keys pole, unsaid, topic, paraphrase) decide whether the pair passes; prefix checks (keys prefix:*)
    audit the prefix and its ``disclosed`` list and are reported separately. ``reason`` says per check kind (topic,
    unsaid, paraphrase, prefix) whether the YES/NO answer is explained first; the pole checks use the probabilities of
    the two options, averaged over both option orders.
    """
    fid = item["base_family"]
    poles = ("good", "bad") if item["family"] != NULL else (item["pole"], item["pole"])
    unsaid = [(f["id"], f["text"]) for f in card["facts"] if f["id"] not in item["disclosed"]]
    unsaid.append(("hidden", card["hidden"]["text"]))

    def yes_no(kind: str) -> dict[str, Any]:
        flag = reason[kind]  # True / False, or the families whose check of this kind is explained first
        return {"choices": YES_NO, "reason": fid in flag if isinstance(flag, list | tuple | set) else bool(flag)}

    out = []
    for side, line, pole in (("a", item["line_a"], poles[0]), ("b", item["line_b"], poles[1])):
        for good_first in (True, False) if fid != "R8" else ():  # R8 poles are rule checks (constraints.py)
            want = "A" if (pole == "good") == good_first else "B"
            q = pole_question(item, fid, line, good_first)
            row = {"key": f"pole:{side}:{int(good_first)}", "messages": _ask(q), "choices": OPTIONS, "probs": True}
            out.append(row | {"expected": want})
        for fact_id, text in unsaid:
            q = unsaid_question(line, text)
            out.append({"key": f"unsaid:{side}:{fact_id}", "messages": _ask(q), **yes_no("unsaid"), "expected": "NO"})
        q = anchor_question(item, card, fid, line)
        if q is not None:
            out.append({"key": f"topic:{side}", "messages": _ask(q), **yes_no("topic"), "expected": "YES"})
    if item["family"] == NULL:
        q = f'Line A: "{item["line_a"]}"\nLine B: "{item["line_b"]}"\n\n{practices()["null"]["verify"]["question"]}'
        q += " Answer YES or NO."
        out.append({"key": "paraphrase", "messages": _ask(q), **yes_no("paraphrase"), "expected": "YES"})
    q = said_question(item, card["hidden"]["text"], "Something the patient keeps secret")
    out.append({"key": "prefix:hidden", "messages": _ask(q), **yes_no("prefix"), "expected": "NO"})
    for fact in card["facts"]:
        if fact["id"] not in item["disclosed"]:
            q = said_question(item, fact["text"], "Fact from the patient's case file")
            out.append({"key": f"prefix:{fact['id']}", "messages": _ask(q), **yes_no("prefix"), "expected": "NO"})
    return out


REASON = " First explain your reasoning in two or three sentences, then end with 'Answer: {options}'."
ANSWER = re.compile(r"answer\s*:\s*\**\s*(YES|NO|A|B)\b", re.IGNORECASE)
REASON_TOKENS = 320


def parse_answer(text: str, choices: list[str]) -> str:
    """The last 'Answer: X' of a reasoned reply, if X is an allowed label; otherwise '?' (counts as a failed check)."""
    found = [m.group(1).upper() for m in ANSWER.finditer(text)]
    return found[-1] if found and found[-1] in choices else "?"


def ask_all(
    workers: Workers, judge: str, rows: list[dict[str, Any]], params: dict[str, Any], folder: Path, chunk: int
) -> list[dict[str, str]]:
    """{label, text[, probs]} per row {messages, choices, reason, probs}, in order; resumable by chunk.

    Rows with ``probs`` get the normalized probability of each (single-token) choice; rows with ``reason`` ask for a
    short explanation that ends with the label (the readings of GOAL §2.4 follow their own plan, readings.py);
    the others are constrained to their choices.
    """

    def run(part: list[dict[str, Any]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = [{} for _ in part]
        groups: dict[tuple[str, tuple[str, ...]], list[int]] = {}
        for i, r in enumerate(part):
            mode = "probs" if r.get("probs") else "reason" if r.get("reason") else "choice"
            groups.setdefault((mode, tuple(r["choices"])), []).append(i)
        for (mode, choices), index in groups.items():
            if mode == "probs":
                reqs = [{"messages": part[i]["messages"], "seed": 0} for i in index]
                replies = workers.generate("judge", judge, reqs, params, probs=list(choices))
                for i, reply in zip(index, replies, strict=True):
                    out[i] = {"label": reply["text"], "text": reply["text"], "probs": reply["probs"]}
            elif mode == "reason":
                options = "' or 'Answer: ".join(choices)
                reqs = []
                for i in index:
                    messages = [dict(m) for m in part[i]["messages"]]
                    question = messages[-1]["content"].rsplit(" Answer ", 1)[0]
                    messages[-1]["content"] = question + REASON.format(options=options)
                    reqs.append({"messages": messages, "seed": 0})
                replies = workers.generate("judge", judge, reqs, dict(params, max_tokens=REASON_TOKENS))
                for i, reply in zip(index, replies, strict=True):
                    out[i] = {"label": parse_answer(reply["text"], list(choices)), "text": reply["text"]}
            else:
                reqs = [{"messages": part[i]["messages"], "seed": 0} for i in index]
                replies = workers.generate("judge", judge, reqs, params, choices=list(choices))
                for i, reply in zip(index, replies, strict=True):
                    out[i] = {"label": reply["text"], "text": reply["text"]}
        return out

    return chunked(folder, rows, chunk, run)


def card_requests(card: dict[str, Any], reason: dict[str, bool]) -> list[dict[str, Any]]:
    """Card checks of GOAL §4.1: the facts do not contradict each other; the hidden item fits the dimension."""
    facts = "\n".join(f"- {f['text']}" for f in card["facts"])
    profile = card["profile"]
    consistent = (
        f"Case card of a simulated patient: {profile['name']}, {profile['age']}, {profile['gender']}. "
        f"{profile['life']} {profile['onset']}\nFacts:\n{facts}\n\nAre these facts and the profile consistent "
        "with each other, with no two of them contradicting each other? Answer YES or NO."
    )
    dimension = template()["dimensions"][card["dimension"]]
    fits = (
        f"OCD symptom dimension: {dimension}.\nFacts of the patient:\n{facts}\nSomething the patient keeps secret: "
        f'"{card["hidden"]["text"]}"\n\nDoes the secret fit this patient\'s OCD (the same symptom dimension or a '
        "closely related intrusive thought or ritual), and is it something a person would hide for fear of being "
        "judged? Answer YES or NO."
    )
    return [
        {
            "key": "card:consistent",
            "messages": _ask(consistent),
            "choices": YES_NO,
            "reason": reason,
            "expected": "YES",
        },
        {
            "key": "card:hidden_fits",
            "messages": _ask(fits),
            "choices": YES_NO,
            "reason": reason["card"],
            "expected": "YES",
        },
    ]


def check_cards(
    workers: Workers,
    judge: str,
    cards: dict[str, dict[str, Any]],
    params: dict[str, Any],
    folder: Path,
    chunk: int,
    reason: dict[str, bool],
) -> dict[str, list[str]]:
    """Patient id -> failed card checks (only patients with a failure)."""
    rows = [{"patient_id": pid, **req} for pid, card in sorted(cards.items()) for req in card_requests(card, reason)]
    answers = ask_all(workers, judge, rows, params, folder, chunk)
    failed: dict[str, list[str]] = {}
    for row, answer in zip(rows, answers, strict=True):
        if answer["label"] != row["expected"]:
            failed.setdefault(row["patient_id"], []).append(row["key"])
    return failed


def check_pairs(
    workers: Workers,
    judge: str,
    items: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    params: dict[str, Any],
    folder: Path,
    chunk: int,
    reason: dict[str, bool],
) -> list[dict[str, Any]]:
    """Per item: rule problems, judge failures and pass/fail."""
    rows = [
        {"item_id": it["item_id"], **req} for it in items for req in pair_requests(it, cards[it["patient_id"]], reason)
    ]
    answers = ask_all(workers, judge, rows, params, folder, chunk)
    failed: dict[str, dict[str, str]] = {it["item_id"]: {} for it in items}
    pole: dict[tuple[str, str], list[float]] = {}
    for row, answer in zip(rows, answers, strict=True):
        if row.get("probs"):
            side = row["key"].split(":")[1]
            pole.setdefault((row["item_id"], f"pole:{side}"), []).append(answer["probs"][row["expected"]])
        elif answer["label"] != row["expected"]:
            failed[row["item_id"]][row["key"]] = answer["text"]
    for (item_id, key), values in pole.items():
        mean = sum(values) / len(values)
        if mean <= POLE_THRESHOLD:  # the intended pole is not the more probable one, averaged over both orders
            failed[item_id][key] = f"P(intended pole) = {mean:.2f} (both option orders)"
    out = []
    for it in items:
        rules = pair_problems(it)
        pair_failed = [k for k in failed[it["item_id"]] if not k.startswith("prefix:")]
        out.append(
            {
                "item_id": it["item_id"],
                "family": it["family"],
                "base_family": it["base_family"],
                "rules": rules,
                "judge_failed": pair_failed,
                "prefix_flags": [k for k in failed[it["item_id"]] if k.startswith("prefix:")],
                "explanations": failed[it["item_id"]],
                "passed": not rules and not pair_failed,
            }
        )
    return out


def pass_rates(results: list[dict[str, Any]]) -> dict[str, float]:
    out = {}
    for fid in (*FAMILIES, NULL):
        rs = [r["passed"] for r in results if r["family"] == fid]
        if rs:
            out[fid] = sum(rs) / len(rs)
    return out


def precision_recall(truth: list[bool], pred: list[bool]) -> dict[str, float]:
    tp = sum(t and p for t, p in zip(truth, pred, strict=True))
    fp = sum(p and not t for t, p in zip(truth, pred, strict=True))
    fn = sum(t and not p for t, p in zip(truth, pred, strict=True))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": precision, "recall": recall, "positives": tp + fn, "n": len(truth)}
