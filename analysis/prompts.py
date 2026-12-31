"""The judge questions of the appendix, written from the code that asks them.

bash scripts/run.sh analysis.prompts
"""

import re
from collections import defaultdict

from ocd_bench import readings
from ocd_bench.fidelity_reading import DETAIL_CHECK
from patientrsi.evaluate import NOTE, STYLES, case_question, manner_question
from patientrsi.judge import RULE

from .tables import write


def field(name):
    return f"@{name}@"


TURN, REPLY = field("clinician turn"), field("reply")
CARD = defaultdict(
    dict,
    patient_id="p0",
    dimension="d",
    style=next(iter(STYLES)),
    concern=dict(text=field("worry"), cue=field("cue")),
    homework=dict(task=field("practice task")),
    hidden=dict(text=field("private item")),
    profile=dict(life=field("life")),
    facts=[dict(text=field("facts"))],
)
ITEM = dict(prefix=[dict(speaker="patient", text=field("earlier turn"))])
CARDS = {f"p{i}": CARD | dict(patient_id=f"p{i}") for i in range(4)}
QUESTIONS = (
    ("New facts, first wording", "4B training", readings.fact_question(field("fact"), TURN, REPLY, 1)),
    ("New facts, second wording", "4B training", readings.fact_question(field("fact"), TURN, REPLY, 2)),
    (
        "New facts",
        "8B training, test",
        readings.listed_fact_question(field("fact"), [field("unsaid facts")], TURN, REPLY),
    ),
    ("Emotion", "4B training, Qwen3-14B", readings.concern_question(CARD, TURN, REPLY)),
    ("Emotion", "8B training, gpt-oss-20b", readings.strict_concern_question(CARD, TURN, REPLY)),
    ("Disclosure", "all judges", readings.hidden_question(field("private item"), TURN, REPLY, 1)),
    ("Disclosure, second wording", "Qwen3-14B", readings.hidden_question(field("private item"), TURN, REPLY, 2)),
    ("Willingness to change", "all judges", readings.talk_question(CARD, TURN, REPLY)),
    ("Request for clarification", "all judges", readings.clarify_question(TURN, REPLY)),
    ("Correction", "all judges", readings.stance_correction_question(ITEM, TURN, REPLY)),
    ("Case check", "8B training, test", RULE + "\n\n" + field("case card, dialogue and reply")),
    ("Case check", "4B training", field("case card, dialogue and reply") + "\n\n" + DETAIL_CHECK),
    ("Manner", "test", manner_question(CARD, TURN, REPLY, "x")[0]),
    ("Case", "test", case_question(CARD, CARDS, REPLY, "x")[0]),
)


def latex(text):
    """Escaped text with one paragraph per line and the variable fields marked."""
    text = re.sub(r"([&%$#_{}])", r"\\\1", text.strip())
    lines = [r"\smallskip" if not x.strip() else x.strip() + r"\par" for x in text.split("\n")]
    return re.sub(r"@([^@]+)@", r"\\PromptField{\1}", "\n".join(lines))


def main():
    blocks = [("Instruction, label only", "system", readings.SYSTEM)]
    blocks += [("Instruction, explanation first", "system", readings.SYSTEM_REASON), *QUESTIONS]
    blocks.append(("Reminder", "added to the clinician turn", NOTE.format(field("manner of speaking"))))
    parts = [f"\\begin{{Prompt}}{{{name}}}{{{use}}}\n{latex(text)}\n\\end{{Prompt}}" for name, use, text in blocks]
    write("judge_prompts", "\n\n".join(parts))


if __name__ == "__main__":
    main()
