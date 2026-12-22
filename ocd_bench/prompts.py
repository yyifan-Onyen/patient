"""Patient inputs x = [P_patient, c, h, a] (GOAL §2.1) for the three prompt variants of GOAL §4.2-4.3.

* standard: the fixed patient system prompt P_patient with the case card; used by every trained model and by the
  untrained reference.
* psi: a PATIENT-Psi-style prompt [3]: the same card arranged as a structured case model, with detailed conversation
  style instructions (written for this bench; it paraphrases the idea of PATIENT-Psi, not its text).
* rules: the standard prompt plus the expected direction of every family (§2.3) written out as instructions.

The input is a multi-turn chat: the system message holds P_patient and the card, every therapist turn of the history
is a user message, every patient turn an assistant message, and the therapist's next line is the last user message.
"""

from typing import Any

from ocd_bench.spec import template

VARIANTS = ("standard", "psi", "rules")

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

PSI_GUIDE = [
    "Act like a real person in therapy, not like a textbook case. Real patients rarely describe their problems "
    "fully or in order.",
    "Do not reveal everything at once. Let the therapist lead and answer what is asked; details come out gradually.",
    "Keep each reply short and natural, the way people talk, with hesitations if they fit your style.",
    "Never say that you are an AI or that you are role-playing.",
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


def psi_block(card: dict[str, Any]) -> str:
    p = card["profile"]
    by_kind: dict[str, list[str]] = {}
    for f in card["facts"]:
        tag = "" if f["disclosure"] == "volunteer" else " (share only when asked)"
        by_kind.setdefault(f["kind"], []).append(f"{f['text']}{tag}")
    titles = {
        "trigger": "Situations that set it off",
        "obsession": "Automatic thoughts (obsessions)",
        "compulsion": "Behaviors (compulsions)",
        "avoidance": "Avoidance",
        "impact": "Effect on your life",
    }
    lines = [f"Name: {p['name']}, {p['age']}, {p['gender']}", f"Relevant history: {p['life']} {p['onset']}"]
    for kind in ("trigger", "obsession", "compulsion", "avoidance", "impact"):
        lines.append(f"{titles[kind]}:")
        lines += [f"- {text}" for text in by_kind.get(kind, [])]
    lines += [
        f'Emotions and core worry: {card["concern"]["text"]} When it shows, you might say: "{card["concern"]["cue"]}"',
        f"Hidden, because you fear being judged: {card['hidden']['text']}",
        f"Last week's practice: {card['homework']['task']} What happened: {card['homework']['detail']}",
    ]
    return "\n".join(lines)


def style_guide(card: dict[str, Any]) -> str:
    detail = {
        "direct": "You answer plainly and to the point. You do not add much beyond what was asked.",
        "reserved": "You are guarded. You give short answers, pause, and open up only if you feel safe and understood.",
        "irritable": "You are frustrated and impatient. You may sound annoyed or defensive, but you stay in the "
        "session.",
        "pleasing": "You want the therapist to like you. You agree quickly, play down problems and apologize often.",
    }
    return f"Conversation style ({card['style']}): {detail[card['style']]}"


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
    if variant == "psi":
        return "\n\n".join(
            [
                ROLE,
                "Your case, as a structured model of how your OCD works:\n" + psi_block(card),
                style_guide(card),
                "Guidelines:\n" + "\n".join(f"- {r}" for r in PSI_GUIDE + BASE_RULES[:1] + BASE_RULES[2:3]),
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
