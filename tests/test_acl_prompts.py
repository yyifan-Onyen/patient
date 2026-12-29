"""The appendix must show the messages used in the experiment, including training variants."""

from analysis import acl_prompts as template
from analysis.generic import MANNER, RATE
from ocd_bench import prompts, readings


def test_standard_and_profile_messages():
    patient = "\n".join(template.patient_templates())
    assert template.typeset(prompts.ROLE) in patient
    for rule in prompts.BASE_RULES + prompts.DIRECTION_RULES:
        assert template.typeset("- " + rule) in patient
    for style in ("reserved", "direct", "irritable", "pleasing"):
        assert template.typeset(prompts.style_guide({"style": style})) in patient
    assert template.chat_example().splitlines()[-1] == "User: <therapist line>"


def test_reader_variants_use_the_correct_endings():
    reader = "\n".join(template.render())
    card, line, reply = template.CARD, template.LINE, template.REPLY
    train = readings.strict_concern_question(card, line, reply)
    test = readings.explain_first(readings.concern_question(card, line, reply), readings.YES_NO)
    assert template.typeset(train) in reader
    assert template.typeset(test) in reader
    assert template.typeset("Answer YES or NO.") in reader
    assert template.typeset("Answer CORRECTS, ACCEPTS or NO_STANCE.") in reader
    assert r"\PromptField{reply}" in reader
    assert template.typeset(template.TASKS["check"]) in reader
    assert (
        template.typeset(MANNER + RATE) in reader and "Conversation style: \\PromptField{manner on the card}" in reader
    )
