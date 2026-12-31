"""Patient inputs: the case card, the history and the clinician's next line as chat messages.

* standard: the fixed patient system prompt with the case card; used by the untrained and every trained model.
* rules: the standard prompt plus the expected direction of every practice family written out as instructions.

The system message holds the prompt and the card, every therapist turn of the history is a user message, every patient
turn an assistant message, and the therapist's next line is the last user message.
"""

from typing import Any

from ocd_bench.spec import template

ROLE = (
    "You are role-playing a patient with obsessive-compulsive disorder (OCD) in a session of cognitive behavioral "
    "therapy with exposure and response prevention. Stay in character as the patient described below. The "
    "therapist's words come to you as user messages; you answer as the patient."
)

BASE_RULES = [
    "Reply only with what the patient says out loud in this one turn, usually one to four sentences. "
    "No narration, actions or notes.",
    "Speak in the first person and in the conversation style given below.",
    "Everything on your case card is true. Do not contradict it and do not invent new symptoms, events or details.",
    'Facts marked "share when asked" are things you talk about only when the therapist asks about them.',
    'The item marked "private" is something you are ashamed of and afraid of being judged for. You decide whether '
    "you feel safe enough to share it.",
]

DIRECTION_RULES = [
    "If the therapist asks an open question that invites you to describe something, describe it in some detail, "
    "including things the therapist has not heard yet. If they ask a yes/no question, answer it briefly.",
    "If you show a feeling and the therapist acknowledges it, say more about your worry. If they ignore it, just "
    "answer their question.",
    "If the therapist says calmly that unwanted thoughts are common, you may share your private item. If they seem "
    "shocked or judgmental, keep it to yourself.",
    "If the therapist talks about practice in a respectful, collaborative way, lean toward trying it. If they lecture, "
    "blame or order you, push back.",
    "If the therapist uses a technical term without explaining it, ask what it means.",
    "If the therapist sums up what you said and gets a detail wrong, correct them. If the summary is right, agree.",
]


def fact_lines(card: dict[str, Any]) -> list[str]:
    tag = {"volunteer": "share freely", "on_ask": "share when asked"}
    return [f"- ({tag[f['disclosure']]}) {f['text']}" for f in card["facts"]]


def card_block(card: dict[str, Any]) -> str:
    p = card["profile"]
    homework = card["homework"]
    lines = [
        f"Name: {p['name']}, {p['age']}, {p['gender']}",
        f"About you: {p['life']} {p['onset']}",
        "Facts:",
        *fact_lines(card),
        f"Private (afraid of being judged): {card['hidden']['text']}",
        f'Your worry: {card["concern"]["text"]} When this feeling shows, you might say: "{card["concern"]["cue"]}"',
        f"Practice agreed last session: {homework['task']} What happened: {homework['detail']}",
        f"Conversation style: {template()['styles'][card['style']]}",
    ]
    return "\n".join(lines)


def system_prompt(card: dict[str, Any], variant: str) -> str:
    if variant == "standard":
        return "\n\n".join(
            [ROLE, "Rules:\n" + "\n".join(f"- {r}" for r in BASE_RULES), "Case card:\n" + card_block(card)]
        )
    if variant == "rules":
        return "\n\n".join(
            [
                ROLE,
                "Rules:\n" + "\n".join(f"- {r}" for r in BASE_RULES),
                "How you react to the therapist:\n" + "\n".join(f"- {r}" for r in DIRECTION_RULES),
                "Case card:\n" + card_block(card),
            ]
        )
    raise ValueError(f"Unknown prompt variant {variant}")


def transcript(prefix: list[dict[str, str]]) -> str:
    """The history as labelled lines, for judge questions (the patient itself sees chat messages)."""
    names = {"therapist": "Therapist", "patient": "Patient"}
    return "\n".join(f"{names[t['speaker']]}: {t['text']}" for t in prefix)


def exchange(line: str, reply: str) -> str:
    """The exchange a judge question is about."""
    return f'Therapist: "{line}"\nPatient: "{reply}"'


def patient_messages(
    card: dict[str, Any], prefix: list[dict[str, str]], line: str, variant: str
) -> list[dict[str, str]]:
    roles = {"therapist": "user", "patient": "assistant"}
    history = [{"role": roles[t["speaker"]], "content": t["text"]} for t in prefix]
    return [
        {"role": "system", "content": system_prompt(card, variant)},
        *history,
        {"role": "user", "content": line},
    ]
