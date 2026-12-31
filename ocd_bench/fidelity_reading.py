"""The case check of one patient reply: what the judge is shown, and the detail-by-detail question. Pure functions."""

from typing import Any

from ocd_bench.prompts import exchange, transcript

DETAIL_CHECK = (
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
