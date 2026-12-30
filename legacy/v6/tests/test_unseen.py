import pytest

from analysis.unseen import NEW, POLICIES, case, identical, recognized, swap, table
from ocd_bench.spec import template

KIND = ("trained", "new")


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


def test_the_untrained_row_has_no_difference_to_itself():
    entry = dict(mean=40.0, delta=-9.0, delta_ci=[-12.0, -6.0], identical=[(10.0, 1.0), (20.0, 2.0)], words=24.4)
    rows = table({"4B": {f"{p}, {kind}": entry for p in POLICIES["acl21"] for kind in KIND}})
    assert r"Untrained & $40.0$ &  & $15.0$ & $1.5$ & $40.0$ &  & $15.0$ & $1.5$ & $24$ \\" in rows
    runs = {"Untrained": entry, "vanilla-20261210": entry, "vanilla-20261211": entry | dict(delta=-13.0)}
    more = table({"4B, further runs": {f"{p}, {k}": x for p, x in runs.items() for k in KIND}})
    assert any(r.startswith(r"Vanilla GRPO, seeds 4, 5 & $40.0$ & $-11.0$\,$(-13.0,-9.0)$ & $15.0$") for r in more)
    more = table({"4B, further runs": {f"vanilla-20261210, {k}": entry for k in KIND}})
    assert any(r.startswith(r"Vanilla GRPO, seed 4 & $40.0$ & $-9.0$\,$[-12.0,-6.0]$") for r in more)
    assert any(r.startswith(r"DPO & $40.0$ & $-9.0$\,$[-12.0,-6.0]$ & $15.0$ & $1.5$ & $40.0$") for r in rows)


def test_identical_replies_are_counted_within_and_across_manners():
    texts = dict(formal=["Yes."] * 2, joking=["Yes.", "No."])
    got = identical([dict(line=1, manner=m, text=t) for m, ts in texts.items() for t in ts])
    assert got == (50.0, 50.0)
