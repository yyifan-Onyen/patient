import pytest

from analysis.early import allowed
from analysis.near import near
from ocd_bench import sampling
from ocd_bench.spec import template


def test_training_prompts_end_with_the_own_manner_and_nothing_else_changes(monkeypatch):
    styles = template()["styles"]
    monkeypatch.setattr(
        sampling, "patient_messages", lambda card, prefix, line, variant: [dict(role="user", content=line)]
    )
    cards = {s: dict(style=s) for s in styles}
    items = [dict(item_id=f"i-{s}", patient_id=s, prefix=[], line_a="A?", line_b="B?") for s in styles]
    old = sampling.patient_rows(items, cards, "standard", 2, ("a", "b"), 7)
    new = near(sampling.patient_rows)(items, cards, "standard", 2, ("a", "b"), 7)
    assert len(old) == len(new) == 16
    for x, y in zip(old, new, strict=True):
        assert {k: v for k, v in x.items() if k != "messages"} == {k: v for k, v in y.items() if k != "messages"}
        s = x["item_id"][2:]
        assert (
            y["messages"][-1]["content"]
            == f"{x['messages'][-1]['content']}\n\n(Stay in your conversation style: {styles[s]})"
        )


@pytest.mark.parametrize(
    "kind, lost, go", [("kl05", [False, True], False), ("kl05", [False], True), ("rubric", [True], True)]
)
def test_a_lost_seed_stops_only_the_remedies(kind, lost, go):
    assert allowed(kind, [dict(lost=x) for x in lost]) is go
