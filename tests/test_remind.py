import pytest

from analysis.remind import described, remind
from ocd_bench.spec import template


def test_only_the_last_clinician_turn_changes_and_names_the_own_manner():
    styles = template()["styles"]
    cards = {f"p-{s}": dict(style=s) for s in styles}
    items = [dict(item_id=f"i-{s}", patient_id=f"p-{s}") for s in styles]
    rows = [
        dict(item_id=f"i-{s}", messages=[dict(role="system", content="card"), dict(role="user", content="How so?")])
        for s in styles
    ]
    got = remind(rows, described(cards, items))
    for r, s, old in zip(got, styles, rows, strict=True):
        assert r["messages"][0] == old["messages"][0]
        assert r["messages"][1]["content"] == f"How so?\n\n(Stay in your conversation style: {styles[s]})"
        assert old["messages"][1]["content"] == "How so?"
    with pytest.raises(ValueError):
        remind([dict(rows[0], messages=[dict(role="assistant", content="Hi")])], described(cards, items))
