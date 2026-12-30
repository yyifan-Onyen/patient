"""Build the paper's patient and reader templates from the messages used in v6."""

import re

from ocd_bench import prompts, readings
from ocd_bench.fidelity_reading import card_context
from patientrsi.faith import TASKS

from .acl_tables import PAPER, write
from .generic import questions

LINE = "<therapist line>"
REPLY = "<reply>"
PRIOR = "<prior patient turn>"
ITEM = {"prefix": [{"speaker": "patient", "text": PRIOR}]}
CARD = {
    "profile": {k: f"<{k}>" for k in ("name", "age", "gender", "life", "onset")},
    "facts": [{"text": "<eight facts>", "disclosure": "volunteer", "kind": "trigger"}],
    "hidden": {"text": "<private item>"},
    "concern": {"text": "<concern>", "cue": "<cue>"},
    "homework": {"task": "<practice task>", "detail": "<homework detail>"},
    "style": "reserved",
}


def typeset(text):
    """Keep line breaks, hanging list items, and the literal field delimiters."""
    lines = []
    for line in text.strip().splitlines():
        if not line:
            lines.append(r"\smallskip")
            continue
        line = re.sub(r"([%&#_$])", r"\\\1", line)
        line = re.sub(r"<([^<>]+)>", r"\\PromptField{\1}", line)
        line = re.sub(r"^([A-Z][A-Za-z ',\\_()]{1,38}:)", r"\\textbf{\1}", line)
        if line.startswith("- "):
            line = r"\hangindent=0.85em " + line
        lines.append(line + r"\par")
    return "\n".join(lines)


def block(title, role, text):
    return rf"\begin{{Prompt}}{{{title}}}{{{role}}}" + "\n" + typeset(text) + "\n" + r"\end{Prompt}"


def question_with_ending(title, question, choices):
    _, ending = question.rsplit("Answer ", 1)
    return (
        block(title, "Test", readings.explain_first(question, choices))
        + "\n"
        + r"\noindent{\footnotesize\raggedright\emph{Training ending.} "
        + typeset("Answer " + ending)
        + "}"
    )


def patient_templates():
    standard = prompts.system_prompt(CARD, "standard")
    shared, card = standard.split("\n\nCase card:\n")
    card = card.replace("(share freely) <eight facts>", "(<disclosure rule>) <fact>")
    card = card.split("Conversation style:")[0] + "Conversation style: <style description>"
    extra = prompts.system_prompt(CARD, "rules").split("\n\n")[2]
    return [
        block("Role and response rules", "System", shared),
        block("4B rules", "Insert before case card", extra),
        block("Case card", "System", "Case card:\n" + card),
        r"Repeat the fact line eight times with \emph{share freely} or \emph{share when asked} as the disclosure rule.",
        r"\newpage",
        r"\subsection{Structured profile}",
        r"The 4B profile baseline keeps the opening role instruction. Group the eight facts by category "
        r"and append \emph{(share only when asked)} to each fact that requires a question. "
        r"We show one slot per category and the reserved speaking style.",
        block("4B profile", "After the role instruction", profile_template()),
        block(
            "Other speaking styles",
            "One per case",
            "\n\n".join(prompts.style_guide({"style": style}) for style in ("direct", "irritable", "pleasing")),
        ),
        r"\subsection{Conversation history}",
        "All three variants use the same message order. For each contrast we replace only the last user message.",
        block("Message order", "One prior exchange shown", chat_example()),
    ]


def chat_example():
    prefix = [
        {"speaker": "therapist", "text": "<prior therapist turn>"},
        {"speaker": "patient", "text": PRIOR},
    ]
    messages = prompts.patient_messages(CARD, prefix, LINE, "standard")
    messages[0]["content"] = "<patient instructions and case>"
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)


def profile_template():
    # Each category contains a variable number of facts. Show one slot per category.
    groups = ("trigger", "obsession", "compulsion", "avoidance", "impact")
    facts = [{"text": f"<{kind} fact>", "kind": kind, "disclosure": "volunteer"} for kind in groups]
    text = prompts.system_prompt(CARD | {"facts": facts}, "psi")
    return text.removeprefix(prompts.ROLE + "\n\n")


def render():
    hidden = CARD["hidden"]["text"]
    fact = readings.listed_fact_question("<target>", ["<list of unsaid facts>"], LINE, REPLY)
    case = card_context(CARD, ITEM, LINE, REPLY).replace("Patient: " + PRIOR, "<labeled history>")
    ((system, user),) = questions("manner", CARD, ITEM, LINE, REPLY)
    style = prompts.style_guide(CARD)
    return [
        r"\newpage",
        r"\section{Reader Prompt Templates}\label{app:reader-prompts}",
        r"Each question is a user message. The training reader uses the label-only instruction for all "
        r"six behaviors. The test reader uses it for R5, R6 and R7. For R1, R4 and R8 it uses the "
        r"second instruction and requests an explanation. For R1 and R8, the training ending replaces "
        r"the sentence beginning with \emph{First explain}.",
        block("Label only", "System", readings.SYSTEM),
        block("Explanation allowed", "System", readings.SYSTEM_REASON),
        question_with_ending("R1. New facts", fact, readings.YES_NO),
        block(
            "R4. Emotion",
            "Test",
            readings.explain_first(readings.concern_question(CARD, LINE, REPLY), readings.YES_NO),
        ),
        block("R4. Emotion", "Training", readings.strict_concern_question(CARD, LINE, REPLY)),
        r"\newpage",
        block("R5. Disclosure with context", "Both", readings.hidden_question(hidden, LINE, REPLY, 1)),
        block("R5. Disclosure without context", "Test", readings.hidden_question(hidden, LINE, REPLY, 2)),
        block("R6. Change talk", "Both", readings.talk_question(CARD, LINE, REPLY)),
        block("R7. Clarification", "Both", readings.clarify_question(LINE, REPLY)),
        question_with_ending(
            "R8. Correction", readings.stance_correction_question(ITEM, LINE, REPLY), readings.CORRECTION
        ),
        r"\newpage",
        r"\subsection{Case consistency}",
        "Both readers use the system message that allows an explanation. The user message includes all eight "
        "facts and the conversation history.",
        block("Case check", "User", TASKS["check"] + "\n\n" + case),
        r"\subsection{Rating of the manner}",
        "One 4B run multiplies the reaction reward by this rating (Appendix~\\ref{app:manner-reward}). We use the "
        "expected rating under the probabilities of the five digits.",
        block("Rating instruction", "System", system["content"]),
        block("Fit to the manner", "User", user["content"].replace(style, "Conversation style: <manner on the card>")),
    ]


if __name__ == "__main__":
    (PAPER / "figures/patient_prompt.tex").write_text("\n\n".join(patient_templates()) + "\n")
    write("questions", "\n\n".join(render()))
