"""Only what the patient says aloud is kept."""

import json

import pytest

from analysis import stage_report
from analysis.stage import spoken
from patientrsi.protocol import K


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
        ("*sighs* I told you. *pauses* Twice.", "I told you. Twice."),
        ("You think *my* child, *really*, is safe?", "You think my child, really, is safe?"),
        (
            "```\nHell no. It'll burn.\n```\n\n---\n\n**Note:** The response reflects impatience.",
            "Hell no. It'll burn.",
        ),
        ("Yes, on Fridays.\n\n**Note:** This fits the reserved style.", "Yes, on Fridays."),
        ("I made a note: check the hob twice.", "I made a note: check the hob twice."),
    ],
)
def test_spoken(text, said):
    assert spoken(text) == said


def test_plain_replies_stay_as_they_are():
    text = "Yes. I check the taps, then the hob... It's 20 minutes, most nights!"
    assert spoken(text) == text


def test_the_comparison_uses_only_groups_with_both_kinds(monkeypatch, tmp_path):
    texts = ["(Sighs.) Yes."] * 2 + ["Yes."] * (K - 2) + ["Yes."] * K + ["(Sighs.) No."] * K
    reward = [1.0] * 2 + [0.5] * (K - 2) + [9.0] * K + [-9.0] * K
    folder = tmp_path / "run/name/draws"
    folder.mkdir(parents=True)
    d = dict(replies=[dict(text=t) for t in texts], reward=reward, speaker=[0.25] * len(texts))
    (folder / "000.json").write_text(json.dumps(d))
    monkeypatch.setattr(stage_report, "RUNS", tmp_path)
    got = stage_report.favored("run", "name")
    assert got["advantage"] == [0.5] * 3 + [1] and got["speaker"] == [0.0] * 3 + [1]
    assert got["length"] == pytest.approx([1.0] * 3 + [1])  # the first group is the only one with both kinds
