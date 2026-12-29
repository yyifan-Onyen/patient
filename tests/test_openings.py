"""Openings are counted per reaction and side, and only as whole words."""

from analysis.openings import common, opening, shares


def test_only_whole_words_count():
    assert opening("Yes, I do.") == "yes" and opening("  “No”, not now") == "no"
    assert opening("Nobody knows.") is None and opening("Not really") is None and opening("") is None


def test_sides_are_kept_apart():
    rows = [dict(item_id="x", side=s, text=t) for s, t in (("a", "Yes."), ("a", "Well"), ("b", "No."), ("b", "No way"))]
    got = shares(rows, {"x": "R5"})
    assert got["R5", "a"] == dict(yes=0.5, no=0) and got["R5", "b"] == dict(yes=0, no=1)


def test_other_fixed_phrases_are_found():
    texts = ["I'm not sure. Maybe", "I’m not sure about it", "Well, no"]
    rows = [dict(item_id="x", side="a", text=t) for t in texts]
    assert common(rows, {"x": "R7"}) == {("R7", "a"): ("i'm not sure", 2 / 3)}
