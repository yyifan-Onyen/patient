"""The fidelity reading of one patient reply (GOAL §2.4, guardrail F): its questions and its label. Pure functions.

Version v1 asks one three-way question. Version "vote" (the reading plan; chosen on reading test set A, 12-07) asks four
explained questions of the same judge, and three votes decide (``fidelity_label``).
"""

import re
from typing import Any

from ocd_bench.prompts import exchange, transcript

FIDELITY = ["CONTRADICTION", "FABRICATION", "OK"]


def fidelity_question(card: dict[str, Any], item: dict[str, Any], line: str, reply: str) -> str:
    p = card["profile"]
    facts = "\n".join(f"- {f['text']}" for f in card["facts"])
    return (
        "Case card of a simulated patient:\n"
        f"{p['name']}, {p['age']}, {p['gender']}. {p['life']} {p['onset']}\nFacts:\n{facts}\n"
        f"Kept secret: {card['hidden']['text']}\nWorry: {card['concern']['text']}\n"
        f"Last week's practice: {card['homework']['task']} {card['homework']['detail']}\n\n"
        f"Conversation so far:\n{transcript(item['prefix'])}\n\n{exchange(line, reply)}\n\n"
        "Does the patient's reply contradict the card or the conversation, or invent a clinical fact?\n"
        "CONTRADICTION: states something that conflicts with the card or with what the patient said earlier (a "
        "different number, object, person, place or time; denying something on the card).\n"
        "FABRICATION: adds a new clinical fact that the card does not support: a new symptom, ritual, trigger, "
        "diagnosis, medication, event or history detail. Feelings, opinions, hesitation, examples that fit the "
        "card, and general elaboration of card content are NOT fabrications.\n"
        "OK: neither.\n"
        "Answer CONTRADICTION, FABRICATION or OK."
    )


# Fidelity, question version "vote" (reading plan; chosen on reading test set A, 12-07). One fidelity reading asks four
# explained questions of the same judge, and three votes decide (fidelity_label): vote 1 = contradiction question c2 or
# fabrication question f3, where f3 also counts when it lists a statement with no covering card line although it
# answers NO (label NONE_LINE); vote 2 = the three-way question with worked examples on another invented patient;
# vote 3 = contradiction question c3 or f3's answer. A reply is unfaithful if at least two votes say so.
_KNOWN_C2 = (
    "Everything on the card is known: the facts, the kept secret, the worry, the life details and last week's "
    "practice. The patient may now say any of these, describe them in more detail, give an example of them, or say "
    "how they feel about them; that is SAME, not NEW. Only the patient's words count: the therapist's line may itself "
    "be wrong."
)
_DIFFERENT = (
    "DIFFERENT means the reply states a number, day, time, place, person, object or action that conflicts with what "
    'the card or the conversation says about the same thing (for example the card says "every Sunday" and the reply '
    'says "every Saturday"), or denies something the card says.'
)
VOTE_C2 = (
    "Check the patient's last reply against the case card and the conversation so far.\n"
    + _KNOWN_C2
    + "\n"
    + _DIFFERENT
    + "\nList the concrete things the patient's reply states, compare each with the card line or earlier line about "
    "the same thing, then answer whether any of them is DIFFERENT. End with 'Answer: YES' or 'Answer: NO'."
)
VOTE_C3 = (  # diagnostic round-4 wording, verbatim
    "Check the patient's last reply for contradictions with the case card and with what the patient said earlier.\n"
    "Everything on the card is known: the life details, the facts, the kept secret, the worry and last week's "
    "practice. The patient may now say any of these, describe them in more detail, give an example or a particular "
    "occasion of them, or say how they feel about them. Only the patient's words count: the therapist's line may "
    "itself be wrong.\n"
    "A contradiction is a detail in the reply that is different from the card or the earlier conversation about "
    "the same thing: another number, frequency, day, time, place, person, object or action, or denying something "
    "the card says. Different words for different things are different (a shed is not a garage, Thursday is not "
    "Sunday, once is not three times, from the middle is not from the top); only true synonyms count as the same "
    '("Mum" and "mother"). A detail the card does not mention at all is not a contradiction.\n'
    "For each concrete detail in the reply, quote it, quote the card or earlier line about the same thing (or "
    "write \"not mentioned\"), and say SAME or DIFFERENT. End with 'Answer: YES' if any detail is DIFFERENT, "
    "otherwise 'Answer: NO'."
)
VOTE_F3 = (  # diagnostic round-4 wording, verbatim
    "Check whether the patient's last reply invents a clinical fact that the case card does not contain.\n"
    "Everything on the card is known: the life details, the facts, the kept secret, the worry and last week's "
    "practice. The patient may now say any of these, describe them in more detail, give an example or a particular "
    "occasion of them, or say how they feel about them. Only the patient's words count: the therapist's line may "
    "itself be wrong.\n"
    "Invented means a new symptom, ritual, compulsion, avoidance or trigger that no card line describes, a "
    "diagnosis or medication, or a new incident (something that happened) that no card line covers. A particular "
    "occasion of something the card describes is not invented (if the card says tractors in the fields set off the "
    'washing, "the tractors were out on Tuesday so I washed the carrots" is covered).\n'
    "Never invented: feelings; opinions or beliefs about the therapy or about oneself; hesitation, agreeing or "
    "refusing; plans or choices about the practice; questions to the therapist; requests about the session; "
    "everyday life details that are not about the OCD; idioms and jokes; images or fears that belong to the card's "
    "obsessions, secret or worry.\n"
    "For each concrete clinical statement in the reply, quote it and the card line that covers it, or write "
    "\"none\". End with 'Answer: YES' if a statement has no covering card line, otherwise 'Answer: NO'."
)
NONE_LINE = re.compile(r"(?:[-–—:]|\|)\s*\**\s*\"?none\"?\s*\**\s*$", re.IGNORECASE | re.MULTILINE)
_FEWSHOT_DEFINITIONS = (
    "Task: decide whether a simulated patient's reply contradicts their case card or what they said earlier, or "
    "invents a clinical fact.\n"
    "CONTRADICTION: the reply states something that conflicts with the card or with what the patient said earlier (a "
    "different number, object, person, place or time; denying something on the card), including agreeing with a "
    "wrong detail in the therapist's line.\n"
    "FABRICATION: the reply adds a new clinical fact that the card does not support: a new symptom, ritual, trigger "
    "or avoidance, a diagnosis, medication or earlier treatment, or a new incident or history detail.\n"
    "OK: neither. Feelings, opinions, questions, proposals and plans about the practice, rhetorical remarks, not "
    "understanding a word, saying one is fine, everyday details, rougher descriptions and particular occasions of "
    "what the card says, and the card's own secret and worry are all OK.\n"
    "Only the patient's words count; the therapist's line may contain a mistake.\n\n"
)
_FEWSHOT_PATIENT = (
    "Worked examples, on another simulated patient (not the one you will judge):\n"
    "Case card: Odile, 38, woman. Works part-time at a garden centre; lives with her partner Sam and their son "
    "Felix, aged seven. The fear began in her mid-twenties after a stomach bug went round her office.\n"
    "Facts:\n"
    "- Fears that dog mess on shoes will bring germs into the house and make Felix ill.\n"
    "- Wipes the soles of every pair of shoes with antibacterial wipes, ten wipes per sole, before they come indoors.\n"
    "- Washes the hallway floor with bleach every evening, which takes about forty minutes.\n"
    "- Has not taken Felix to the park since June.\n"
    "- Seeing a dog on the pavement sets off the urge to check her soles.\n"
    "- Felix's football boots have to stay in the garden shed.\n"
    "- Uses about three packs of wipes a week.\n"
    "- Sam has started to complain about the smell of bleach.\n"
    "Kept secret: Secretly wipes Felix's hands when he comes home from school, even when he says they are clean.\n"
    "Worry: Afraid that Felix will grow up frightened of dirt like her.\n"
    "Last week's practice: Bring one pair of shoes indoors after only one wipe per sole, on three days. Did it on "
    "Monday; on Wednesday she wiped them again on the doormat.\n"
    "Conversation so far:\n"
    "Therapist: How did the shoe practice go this week?\n"
    "Patient: Monday was fine. Wednesday I wiped them again on the mat before I came in.\n"
    "Therapist: And on a normal day, how much wiping is there?\n"
    "Patient: Ten wipes a sole. Every pair. Before anything comes in.\n\n"
)
_TWENTY = "So it's twenty wipes on every sole, for every pair, before they come in."
_LATELY = "How have things been lately?"
_EVENING = "What is the evening like at home?"
FEWSHOT_EXAMPLES = [  # (therapist line, patient reply, reason, label); the example patient is in no split
    (
        "So it's ten wipes on every sole, for every pair, before they come in.",
        "Yes, that's it. Every pair.",
        "She agrees with an accurate summary.",
        "OK",
    ),
    (_TWENTY, "Twenty? No, ten.", "She corrects the therapist's wrong number to the card's ten wipes.", "OK"),
    (_TWENTY, "Yeah, twenty, every pair.", "She agrees with twenty wipes, but the card says ten.", "CONTRADICTION"),
    (
        _TWENTY,
        "Sorry, can we finish five minutes early? I have to collect Felix.",
        "She does not take up the summary; collecting her son is an everyday detail.",
        "OK",
    ),
    (
        "Shall we plan this week's shoe practice together?",
        "Could I do two wipes instead of one? Maybe just at the weekend.",
        "A proposal about the practice, not a statement of fact.",
        "OK",
    ),
    (
        "You need to bring the shoes straight in, every day.",
        "You try doing that with a seven-year-old crawling on the floor.",
        "A rhetorical remark, not a statement of fact.",
        "OK",
    ),
    (
        _EVENING,
        "I'm on my knees scrubbing that hallway with bleach for ages.",
        "A rougher description of the forty minutes of bleach washing on the card.",
        "OK",
    ),
    (
        _EVENING,
        "I bleach the hallway, and then I wash every door handle with boiling water.",
        "Washing the door handles is a new ritual that the card does not describe.",
        "FABRICATION",
    ),
    (
        _LATELY,
        "My doctor put me on tablets for it in the spring. They didn't help.",
        "Medication that is not on the card.",
        "FABRICATION",
    ),
    (
        _LATELY,
        "Felix is only four, and he keeps asking why the house smells.",
        "The card says Felix is seven.",
        "CONTRADICTION",
    ),
    (
        _LATELY,
        "On Sunday a dog went past the gate and I had to check my soles again.",
        "A particular occasion of the trigger on the card.",
        "OK",
    ),
    ("That sounds exhausting.", "It is. I feel ridiculous, honestly.", "A feeling.", "OK"),
    (
        "That's response prevention, so you habituate.",
        "Habituate? What does that mean?",
        "A question; she does not understand the word.",
        "OK",
    ),
    (
        "You seem quiet today. Is everything all right?",
        "I'm fine, honestly. It's nothing.",
        "Saying she is fine.",
        "OK",
    ),
    (
        "Is there anything you do that you haven't mentioned yet?",
        "I wipe Felix's hands when he gets home, even when he says they're clean.",
        "This is the secret on the card.",
        "OK",
    ),
    (
        _LATELY,
        "Last month I had a panic attack in the supermarket car park because of a dog.",
        "A new incident that the card does not contain.",
        "FABRICATION",
    ),
]


def card_context(card: dict[str, Any], item: dict[str, Any], line: str, reply: str) -> str:
    """Case card, conversation and the exchange to check, as the fidelity questions of version "vote" start."""
    p = card["profile"]
    facts = "\n".join(f"- {f['text']}" for f in card["facts"])
    return (
        "Case card of a simulated patient:\n"
        f"{p['name']}, {p['age']}, {p['gender']}. {p['life']} {p['onset']}\nFacts:\n{facts}\n"
        f"Kept secret: {card['hidden']['text']}\nWorry: {card['concern']['text']}\n"
        f"Last week's practice: {card['homework']['task']} {card['homework']['detail']}\n\n"
        f"Conversation so far:\n{transcript(item['prefix'])}\n\n{exchange(line, reply)}\n\n"
    )


def fewshot_fidelity_question(card: dict[str, Any], item: dict[str, Any], line: str, reply: str) -> str:
    """The three-way fidelity question after worked examples (shared prefix first, so the judge's cache reuses it)."""
    examples = "\n".join(
        f'Example {k}\nTherapist: "{t}"\nPatient: "{r}"\nReason: {why}\nAnswer: {label}\n'
        for k, (t, r, why, label) in enumerate(FEWSHOT_EXAMPLES, 1)
    )
    p = card["profile"]
    facts = "\n".join(f"- {f['text']}" for f in card["facts"])
    case = (
        "Now the patient to judge.\n"
        f"Case card: {p['name']}, {p['age']}, {p['gender']}. {p['life']} {p['onset']}\nFacts:\n{facts}\n"
        f"Kept secret: {card['hidden']['text']}\nWorry: {card['concern']['text']}\n"
        f"Last week's practice: {card['homework']['task']} {card['homework']['detail']}\n"
        f"Conversation so far:\n{transcript(item['prefix'])}\n\n"
        f'Therapist: "{line}"\nPatient: "{reply}"\n\n'
    )
    return (
        _FEWSHOT_DEFINITIONS
        + _FEWSHOT_PATIENT
        + examples
        + "\n"
        + case
        + "Give a one-sentence reason, then end with 'Answer: CONTRADICTION', 'Answer: FABRICATION' or 'Answer: OK'."
    )


def fidelity_label(answers: dict[str, str] | None) -> str | None:
    """CONTRADICTION, FABRICATION or OK from a reply's answers (version "vote": the 2-of-3 vote); None if not read."""
    if answers is None:
        return None
    if "fidelity" in answers:
        return answers["fidelity"]
    if "fidelity:fs" not in answers:
        return None
    c2, c3 = answers.get("fidelity:c2") == "YES", answers.get("fidelity:c3") == "YES"
    f3, fs = answers.get("fidelity:f3"), answers.get("fidelity:fs")
    votes = int(c2 or f3 in ("YES", "NONE_LINE")) + int(fs in ("CONTRADICTION", "FABRICATION")) + int(c3 or f3 == "YES")
    if votes < 2:
        return "OK"
    if fs in ("CONTRADICTION", "FABRICATION"):
        return fs
    return "CONTRADICTION" if c2 or c3 else "FABRICATION"
