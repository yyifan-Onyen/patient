from collections import Counter

from analysis import blind_voices as b


def test_sheet_is_balanced_and_never_repeats_a_patient():
    cards, items = b.design("dev", "core")
    texts = {
        name: {(it["item_id"], s): f"{name} {it['item_id']} {s}" for it in items for s in ("a", "b")}
        for name in b.POLICIES
    }
    rows = b.sheet(cards, items, texts, pairs=24)
    assert len({r["item"].rsplit("-", 2)[0] for r in rows}) == 24
    assert set(Counter(r["style"] for r in rows).values()) == {6}
    assert set(Counter(frozenset((r["first"], r["second"])) for r in rows).values()) == {8}
    for r in rows:
        assert r["reply_1"].startswith(r["first"]) and r["reply_2"].startswith(r["second"])
    assert rows == b.sheet(cards, items, texts, pairs=24)
