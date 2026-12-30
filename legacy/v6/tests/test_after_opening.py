"""The opening is really gone, and both policies are read on the same draws."""

import pytest

from analysis.after_opening import common
from analysis.classifier import tokens


def test_opening_is_dropped_with_its_marks_and_the_defaults_are_unchanged():
    text = "Yes. I do know that. It scares me a lot"
    assert tokens(text, 3, 5)[:3] == ["it", "scares", "me"]
    assert tokens(text, skip=0) == tokens(text) and tokens(text, 2)[:3] == ["yes", ".", "i"]
    assert tokens("Too short", 3, 5) == []


def test_a_draw_counts_only_if_both_are_long_enough():
    rows = lambda *texts: [dict(patient=str(i), text=t) for i, t in enumerate(texts)]  # noqa: E731
    a, b = common(rows("a b c", "a b", "a b c"), rows("x y z", "x y z", "x"), least=3)
    assert [r["patient"] for r in a] == [r["patient"] for r in b] == ["0"]
    with pytest.raises(ValueError, match="Different"):
        common(rows("a"), rows("a", "b"))
