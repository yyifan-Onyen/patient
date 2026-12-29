from analysis.acl_style import STYLES
from analysis.voice_examples import median, share, tex


def lines(same):
    """Four manners with two replies each. ``same`` manners give one common reply."""
    return {s: ["Yes."] * 2 if i < same else [f"{s} a", f"{s} b"] for i, s in enumerate(STYLES)}


def test_the_middle_line_is_shown():
    assert share(lines(4)) == 1 and share(lines(0)) == 0
    assert median({"a": lines(4), "b": lines(0), "c": lines(2)})[1] == "c"


def test_quotes_and_special_characters_are_safe():
    assert tex('100% of "it" & more') == r"100\% of ``it'' \& more"
