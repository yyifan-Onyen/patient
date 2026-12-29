import pytest

from analysis.unseen import NEW, case, recognized, swap
from ocd_bench.spec import template


def test_only_the_description_of_the_manner_changes():
    styles = template()["styles"]
    rows = [
        dict(item_id=f"dev-001-R1-1_{s}", messages=[dict(role="system", content=f"Card\nConversation style: {t}")])
        for s, t in styles.items()
    ]
    got = swap(rows)
    assert [r["manner"] for r in got] == list(NEW)
    assert all(r["messages"][0]["content"] == f"Card\nConversation style: {NEW[r['manner']]}" for r in got)
    with pytest.raises(ValueError):
        swap([dict(rows[0], messages=[dict(role="system", content="Card")])])


def test_recognition_is_scored_per_case_and_finds_a_marked_manner():
    words = {"talkative": "story", "formal": "indeed", "anxious": "sorry", "joking": "ha"}
    replies = [
        dict(case=f"dev-{c:03}", manner=m, text=f"{w} I wash my hands") for c in range(12) for m, w in words.items()
    ] * 3
    got = recognized(replies, list(NEW))
    assert len(got) == 12 and min(got.values()) == 1
    assert case("dev-001-R1-1_direct") == "dev-001"
