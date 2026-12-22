from ocd_bench import likert
from ocd_bench.schema import assemble


def test_question_shows_card_conversation_and_anchors(bundle):
    card, items = assemble(bundle, "dev")
    q = likert.question(card, items[0]["prefix"], "How was the week?", "Fine, I guess.")
    assert card["hidden"]["text"] in q and card["profile"]["name"] in q
    assert items[0]["prefix"][0]["text"] in q and "Default to 3 when in doubt" in q
    assert q.rstrip().endswith("(N is 1, 2, 3, 4 or 5).")


def test_parse_takes_the_last_score():
    assert likert.parse("Natural, some resistance. Score: 3\nScore: **4**") == 4
    assert likert.parse("no score here") is None
    assert likert.parse("Score: 7") is None


def test_pair_records_and_saturation(bundle):
    card, items = assemble(bundle, "dev")
    by = {it["item_id"]: it for it in items}
    item = next(it for it in items if it["family"] == "R1")
    records = [{"item_id": item["item_id"], "replies_a": [0, 1], "replies_b": [2, 3]}]
    replies = [{"text": t} for t in ("a0", "a1", "b0", "b1")]
    rows = likert.pair_rows(by, {item["patient_id"]: card}, records, replies, [item["item_id"]])
    assert [r["side"] for r in rows] == ["a", "a", "b", "b"] and rows[2]["line"] == item["line_b"]
    out = likert.pair_records(rows, [5, 4, 4, None], by)
    assert out[0]["m_a"] == [5, 4] and out[0]["m_b"] == [4] and out[0]["ps"] == 0.75  # R1: side a expected higher
    sat = likert.saturation([5, 4, 4, None])
    assert sat["rated"] == 3 and sat["unparsed"] == 1 and sat["share_4_or_5"] == 1.0
