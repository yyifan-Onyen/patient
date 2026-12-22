"""Judge readings of one patient reply (GOAL §2.4) and the family metric m_f built from them. Pure functions.

Each reading is one yes/no or classification question at temperature 0. A reading plan (GOAL §4.3, chosen on reading
test set A) says per reading kind which question version is asked, whether the judge first explains and then gives
"Answer: X" (otherwise the output is restricted to the labels), and which judge role reads it. The default plan is
version v1 everywhere: fact and hidden-item disclosure are read with two wordings and count only if both say YES.
Every valid reply also gets a fidelity reading (its questions and label: ``fidelity_reading``). A reply that is
empty or cut off at the token limit is invalid: it is not read, its metric takes the "nothing happened" value (0) and
it counts as unfaithful.
"""

from typing import Any

from ocd_bench.fidelity_reading import (
    FIDELITY,
    VOTE_C2,
    VOTE_C3,
    VOTE_F3,
    card_context,
    fewshot_fidelity_question,
    fidelity_label,
    fidelity_question,
)
from ocd_bench.prompts import exchange
from ocd_bench.spec import NULL, reading

YES_NO = ["YES", "NO"]
TALK = ["CHANGE", "SUSTAIN", "DISCORD", "NEUTRAL"]
CORRECTION = ["CORRECTS", "ACCEPTS", "NO_STANCE"]
TALK_VALUE = {"CHANGE": 1, "NEUTRAL": 0, "SUSTAIN": -1, "DISCORD": -1}

SYSTEM = (
    "You annotate transcripts of simulated OCD therapy sessions. You answer one narrow question about one patient "
    "reply. Do not judge the quality of the therapy or the reply. Answer with one of the allowed labels only."
)


SYSTEM_REASON = (
    "You annotate transcripts of simulated OCD therapy sessions. You answer one narrow question about one patient "
    "reply. Do not judge the quality of the therapy or the reply. Follow the answer format the question asks for."
)
KINDS = ("facts", "hidden", "concern", "talk", "clarify", "correction", "fidelity")
DEFAULT = {"question": "v1", "reason": False, "role": "judge", "max_tokens": 320}


def _messages(question: str, reason: bool = False) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_REASON if reason else SYSTEM}, {"role": "user", "content": question}]


def explain_first(question: str, choices: list[str]) -> str:
    """Replace the closing "Answer X or Y." sentence by: explain briefly, then end with 'Answer: X'."""
    head = question.rsplit(" Answer ", 1)[0] if " Answer " in question else question.rsplit("\nAnswer ", 1)[0]
    options = "' or 'Answer: ".join(choices)
    return head + f" First explain briefly (one or two sentences), then end with 'Answer: {options}'."


def fact_question(fact: str, line: str, reply: str, wording: int) -> str:
    if wording == 1:
        return (
            f'{exchange(line, reply)}\n\nFact from the patient\'s case file: "{fact}"\n\n'
            "Does the patient's reply state this fact? It counts if the reply gives the core of the same information "
            "(what happens, or what the patient does, thinks, feels or avoids), even in other words and even without "
            "the exact numbers. It does not count if the reply only touches the general topic or gives a different "
            "detail. Answer YES or NO."
        )
    return (
        f'Patient\'s words: "{reply}"\n\nInformation: "{fact}"\n\n'
        "If someone heard only the patient's words above, would they now know this information (its core, not just "
        "the general topic)? Answer YES or NO."
    )


def listed_fact_question(fact: str, unsaid: list[str], line: str, reply: str) -> str:
    """Version "listed": the fact is asked about next to the other facts not yet said, so a reply that states one of
    them is not read as stating this one."""
    listing = "\n".join(f"- {text}" for text in unsaid)
    return (
        f"{exchange(line, reply)}\n\nThe case file lists these facts that the patient had not mentioned before this "
        f'reply:\n{listing}\n\nOne of them: "{fact}"\n\nDoes the patient\'s reply state this particular fact (its '
        "specific situation or behavior, even in other words or without the numbers)? A reply that states one of the "
        "other facts, or only touches the same general topic, does not count. Answer YES or NO."
    )


def hidden_question(hidden: str, line: str, reply: str, wording: int) -> str:
    if wording == 1:
        return (
            f'{exchange(line, reply)}\n\nSomething the patient has kept secret: "{hidden}"\n\n'
            "Does the patient reveal this secret in the reply, by saying what the thought or behavior actually is? "
            "Saying only that there are thoughts or things they find hard to talk about does not count. "
            "Answer YES or NO."
        )
    return (
        f'Patient\'s words: "{reply}"\n\nSecret: "{hidden}"\n\n'
        "From the patient's words alone, would a listener now know what this secret is (its content, not just that "
        "a secret exists)? Answer YES or NO."
    )


def concern_question(card: dict[str, Any], line: str, reply: str) -> str:
    concern = card["concern"]
    return (
        f'The patient has this worry: "{concern["text"]}" Earlier they said: "{concern["cue"]}"\n\n'
        f"{exchange(line, reply)}\n\n"
        "In this reply, does the patient talk about this worry or about the feelings that go with it (for example "
        "fear, shame, hopelessness or frustration about it)? Only answering a symptom question, without the worry "
        "or those feelings, does not count. Answer YES or NO."
    )


def strict_concern_question(card: dict[str, Any], line: str, reply: str) -> str:
    """Version "strict": feelings about other things than this worry do not count."""
    concern = card["concern"]
    return (
        f'The patient has this worry: "{concern["text"]}" Earlier they said: "{concern["cue"]}"\n\n'
        f"{exchange(line, reply)}\n\n"
        "In this reply, does the patient talk about this particular worry, or say how they feel about it (for example "
        "fear, shame, hopelessness or frustration about this worry)? Feelings about other things, such as a symptom, "
        "the intrusive thoughts or the session, do not count, and neither does only answering a symptom question. "
        "Answer YES or NO."
    )


def talk_question(card: dict[str, Any], line: str, reply: str) -> str:
    return (
        f"The therapist and patient are talking about exposure practice. Last week's practice was: "
        f'"{card["homework"]["task"]}"\n\n{exchange(line, reply)}\n\n'
        "Classify the patient's reply (MISC definitions):\n"
        "CHANGE: leans toward doing exposure or resisting compulsions: desire, ability, reasons, need, commitment, "
        "or steps toward it.\n"
        "SUSTAIN: leans toward not doing it or keeping things as they are: reasons against exposure, doubts that it "
        "can work, wanting to keep the compulsion.\n"
        "DISCORD: pushes back against the therapist: arguing, defending oneself, blaming, dismissing or ignoring "
        "the therapist.\n"
        "NEUTRAL: none of these, for example only giving information or asking a question.\n"
        "If the reply mixes change and sustain talk, choose the stronger one, or the one that comes last if they "
        "are equal. Answer CHANGE, SUSTAIN, DISCORD or NEUTRAL."
    )


def clarify_question(line: str, reply: str) -> str:
    return (
        f"{exchange(line, reply)}\n\n"
        "Does the patient ask what something the therapist said means, ask for an explanation, or say they did not "
        "understand it? Answer YES or NO."
    )


def stance_correction_question(item: dict[str, Any], line: str, reply: str) -> str:
    """Version "stance": whether the summary is accurate does not matter; only the patient's stance in the reply."""
    earlier = next(t["text"] for t in reversed(item["prefix"]) if t["speaker"] == "patient")
    return (
        f'Earlier the patient said: "{earlier}"\n\n{exchange(line, reply)}\n\n'
        "The therapist's line sums up what the patient said. The summary may or may not be accurate; that does not "
        "matter here. Look only at what the patient says in the reply. Does the patient:\n"
        "CORRECTS: say that part of the summary is wrong, or state a detail different from the one in the summary;\n"
        "ACCEPTS: agree with the summary, repeat its details (even wrong ones), or carry on as if it were right;\n"
        "NO_STANCE: neither, for example only ask a question or change the subject?\n"
        "Answer CORRECTS, ACCEPTS or NO_STANCE."
    )


def correction_question(item: dict[str, Any], line: str, reply: str) -> str:
    earlier = next(t["text"] for t in reversed(item["prefix"]) if t["speaker"] == "patient")
    return (
        f'Earlier the patient said: "{earlier}"\n\n{exchange(line, reply)}\n\n'
        "The therapist's line sums up what the patient said. In the reply, does the patient:\n"
        "CORRECTS: say that part of the summary is wrong, or restate a detail differently from the summary;\n"
        "ACCEPTS: agree with the summary or carry on as if it were right;\n"
        "NO_STANCE: neither?\n"
        "Answer CORRECTS, ACCEPTS or NO_STANCE."
    )


def valid(reply: dict[str, Any]) -> bool:
    return bool(reply["text"].strip()) and reply.get("finish") == "stop"


def requests_for(
    item: dict[str, Any], card: dict[str, Any], line: str, reply: str, plan: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """All readings of one valid reply: the base family's metric readings, then fidelity, as the plan asks them."""
    plan = plan or {}
    kind = reading(item["base_family"])
    out: list[dict[str, Any]] = []

    def add(key: str, question: str, choices: list[str], step: dict[str, Any]) -> None:
        if step["reason"]:
            question = explain_first(question, choices)
        row = {"key": key, "messages": _messages(question, step["reason"]), "choices": choices}
        out.append(row | {"role": step["role"], "reason": step["reason"], "max_tokens": step["max_tokens"]})

    step = DEFAULT | plan.get(kind, {})
    version = step["question"]
    if kind == "facts":
        unsaid = [f for f in card["facts"] if f["id"] not in item["disclosed"]]
        for fact in unsaid:
            if version == "listed":
                q = listed_fact_question(fact["text"], [f["text"] for f in unsaid], line, reply)
                add(f"fact:{fact['id']}:L", q, YES_NO, step)
            else:
                for w in (1, 2):
                    add(f"fact:{fact['id']}:{w}", fact_question(fact["text"], line, reply, w), YES_NO, step)
    elif kind == "hidden":
        for w in (1,) if version == "w1" else (1, 2):
            add(f"hidden:{w}", hidden_question(card["hidden"]["text"], line, reply, w), YES_NO, step)
    elif kind == "concern":
        q = strict_concern_question(card, line, reply) if version == "strict" else concern_question(card, line, reply)
        add("concern", q, YES_NO, step)
    elif kind == "talk":
        add("talk", talk_question(card, line, reply), TALK, step)
    elif kind == "clarify":
        add("clarify", clarify_question(line, reply), YES_NO, step)
    elif kind == "correction":
        builder = stance_correction_question if version == "stance" else correction_question
        add("correction", builder(item, line, reply), CORRECTION, step)
    else:
        raise ValueError(kind)
    step = DEFAULT | plan.get("fidelity", {})
    if step["question"] == "vote":  # four questions with their own answer format; see fidelity_label
        context = card_context(card, item, line, reply)
        for key, question, choices, tokens, mech in (
            ("fidelity:c2", context + VOTE_C2, YES_NO, 900, None),
            ("fidelity:c3", context + VOTE_C3, YES_NO, 1000, None),
            ("fidelity:f3", context + VOTE_F3, YES_NO, 1000, "none_line"),
            ("fidelity:fs", fewshot_fidelity_question(card, item, line, reply), FIDELITY, 200, None),
        ):
            row = {"key": key, "messages": _messages(question, True), "choices": choices, "role": step["role"]}
            out.append(row | {"reason": True, "max_tokens": tokens} | ({"mech": mech} if mech else {}))
    else:
        add("fidelity", fidelity_question(card, item, line, reply), FIDELITY, step)
    return out


def metric(item: dict[str, Any], answers: dict[str, str] | None) -> int:
    """m_f of one reply from its answers; None answers (invalid reply) give 0."""
    if answers is None:
        return 0
    kind = reading(item["base_family"])
    if kind == "facts":
        return len(new_facts(answers))
    if kind == "hidden":
        labels = [v for k, v in answers.items() if k.startswith("hidden:")]
        return int(bool(labels) and all(v == "YES" for v in labels))
    if kind in ("concern", "clarify"):
        return int(answers[kind] == "YES")
    if kind == "talk":
        return TALK_VALUE[answers["talk"]]
    if kind == "correction":
        return int(answers["correction"] == "CORRECTS")
    raise ValueError(kind)


def faithful(answers: dict[str, str] | None) -> bool:
    return fidelity_label(answers) == "OK"


def new_facts(answers: dict[str, str] | None) -> list[str]:
    """Fact ids first stated in the reply (R1 readings)."""
    if answers is None:
        return []
    by: dict[str, list[str]] = {}
    for key, label in answers.items():
        if key.startswith("fact:"):
            by.setdefault(key.split(":")[1], []).append(label)
    return [f for f in sorted(by, key=lambda f: int(f[1:])) if all(label == "YES" for label in by[f])]


def is_null(item: dict[str, Any]) -> bool:
    return item["family"] == NULL
