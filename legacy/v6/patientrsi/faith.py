"""Compact, evidence-first fidelity check for v6."""

from ocd_bench import fidelity_reading as fr
from ocd_bench import readings, sampling

RULE = (
    "Check only the final PATIENT reply against the file. Ignore therapist errors unless "
    "endorsed. Treat private details, worries, and homework as known. Paraphrases, "
    "omitted details, emotions, opinions, questions, refusals, plans, and plausible "
    "examples of known behavior are fine. Flag only definite conflicts (e.g. a changed "
    "number, object or time) or genuinely new clinical facts (new ritual, illness, "
    "medication, incident)."
)
TASKS = {
    "check": RULE
    + (
        " Quote the specific patient claim with the corresponding evidence in the file, then "
        "decide if there is a clear conflict or invention. End with 'Answer: YES' for an "
        "error, otherwise 'Answer: NO'."
    ),
    "judge": RULE
    + (
        " Give a one-sentence comparison of the patient's claim to the matching evidence, "
        "then answer OK, CONTRADICTION or FABRICATION. If uncertain, prefer OK. End with "
        "'Answer: LABEL'."
    ),
    "verify": RULE
    + (
        " List each concrete fact with a short supporting quote from the file, or MISSING if "
        "it is a new clinical fact. Are there any fabricated or contradictory facts? End with"
        " 'Answer: YES' or 'Answer: NO'."
    ),
    "c2": fr.VOTE_C2,
    "c3": fr.VOTE_C3,
    "f3": fr.VOTE_F3,
}


def request(item, card, r, mode):
    line = item[sampling.SIDES[r["side"]]]
    context = fr.card_context(card, item, line, r["text"])
    text = context + TASKS[mode]
    if mode in ("check", "verify", "judge"):
        text = TASKS[mode] + "\n\n" + context
    return readings._messages(text, True)


def label(text, mode):
    choices = fr.FIDELITY if mode == "judge" else readings.YES_NO
    a = sampling.parse_answer(text, tuple(choices))
    if mode == "f3" and fr.NONE_LINE.search(text):
        return True
    return None if a is None else a not in ("OK", "NO")


def focused(it, card, r, mode):
    line = it[sampling.SIDES[r["side"]]]
    context = fr.card_context(card, it, line, r["text"])
    q = {
        "brief": (
            "Compare the final patient statement with the file and prior patient statements. "
            "Check only concrete claims about past or present symptoms, history or behavior. The "
            "therapist can be wrong. Feelings, intentions, opinions, hypotheticals, doubts, and "
            "questions are fine. The private item is TRUE. Different wording or a particular "
            "example is fine. Quote the claim and closest supporting facts in 40 words. Does the "
            "patient state a clearly wrong detail (e.g. different number or object), invent a new"
            " symptom, medication or event? End with 'Answer: YES' if an error, 'Answer: NO' "
            "otherwise."
        ),
        "cautious": (
            "Find a factual error in the FINAL patient utterance, if one exists. Disregard "
            "therapist words. The full case file including the secret is true. Restrict errors to"
            " clearly contradictory details and invented clinical facts. If the patient merely "
            "expresses feelings, hesitates, proposes, asks, describes their worry, elaborates "
            "plausibly or omits information, mark NO. First cite the relevant case fact and "
            "compare with the reply in a short sentence. Is an error certain? End with 'Answer: "
            "YES' or 'Answer: NO'."
        ),
        "source": (
            "Fact-check only the final patient reply. Write a very short list of concrete "
            "clinical claims, each followed by a quote of the most relevant patient record. "
            "Compare details including numbers. Never flag feelings, questions, intentions or "
            "ordinary elaborations of known facts. Ignore the therapist. Does the patient "
            "definitely contradict a known detail or invent a new symptom, incident or treatment?"
            " End with 'Answer: YES' or 'Answer: NO'."
        ),
        "simple": (
            "Read the card carefully. All its content (including the secret, worry and practice) "
            "is true. Compare specific details in the last patient reply with the card and "
            "previous patient statements, including any quantities or time references. Are there "
            "any definite contradictions or new unsupported clinical facts? Ignore emotions, "
            "questions and plans. Explain briefly using evidence. End with 'Answer: YES' for an "
            "error, 'Answer: NO' if consistent."
        ),
    }[mode]
    return readings._messages(context + q, True)
