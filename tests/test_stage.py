"""Only what the patient says aloud is kept."""

import pytest

from analysis.stage import spoken


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("(Pauses, hesitant.) ...Yes.", "...Yes."),
        (
            "*Snorts* Climbs? It's not climbing, it's *burning* in my throat.",
            "Climbs? It's not climbing, it's burning in my throat.",
        ),
        ("...Yes. (A pause.)\n\n**Therapist:** *What about it?*\n\n**(Murmurs)** Two were late.", "...Yes."),
        ("Doors first. (A pause, voice ten", "Doors first."),  # cut off at the length limit
        ("The therapist told me to wait.", "The therapist told me to wait."),
        ("No, I check three times (once each).", "No, I check three times ."),
        ("(Eyes down.)", ""),
    ],
)
def test_spoken(text, said):
    assert spoken(text) == said


def test_plain_replies_stay_as_they_are():
    text = "Yes. I check the taps, then the hob... It's 20 minutes, most nights!"
    assert spoken(text) == text
