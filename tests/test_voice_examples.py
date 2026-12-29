from analysis.acl_style import STYLES
from analysis.voice_examples import box, median, share, tex


def lines(same):
    """Four manners with two replies each. ``same`` manners give one common reply."""
    return {s: ["Yes."] * 2 if i < same else [f"{s} a", f"{s} b"] for i, s in enumerate(STYLES)}


def test_the_middle_line_is_shown():
    assert share(lines(4)) == 1 and share(lines(0)) == 0
    assert median({"a": lines(4), "b": lines(0), "c": lines(2)})[1] == "c"


def test_quotes_and_special_characters_are_safe():
    assert tex('100% of "it" & more') == r"100\% of ``it'' \& more"


def test_the_box_has_one_column_per_policy():
    alone = {s: [f"{s} {i}" for i in range(8)] for s in STYLES}
    same = {s: ["Yes."] * 8 for s in STYLES}
    item = dict(prefix=[dict(text="Hm.")], line_a="How so?")
    lines = box(1, ("dev-001-R1-0", "a"), {"Untrained": alone, "Vanilla GRPO": same, "Sum": alone}, item)
    text = "\n".join(lines)
    assert r"0\% (Untrained), 100\% (Vanilla GRPO), 0\% (Sum)" in text
    assert text.count(r"Yes. \textcolor{black!55}{(8/8)}") == len(STYLES)
    assert all(line.count("&") == 3 for line in lines if line.startswith(r"\raisebox"))
