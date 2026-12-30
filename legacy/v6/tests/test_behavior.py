import math

from analysis import behavior


def test_distinct_counts_unique_ngrams_over_all_replies():
    texts = ["I wash my hands", "I wash my car"]
    assert math.isclose(behavior.distinct(texts, 1), 5 / 8)
    assert math.isclose(behavior.distinct(texts, 3), 3 / 4)
    assert math.isnan(behavior.distinct(["one"], 2))


def test_describe_uses_both_sides_and_skips_empty_replies():
    records = [{"family": "R7", "m_a": [1, 1], "m_b": [0, 1], "ps": 0.75, "patient_id": "p", "faithful": [True]}]
    replies = [
        {"side": "a", "text": "What does that mean?"},
        {"side": "b", "text": "Okay."},
        {"side": "b", "text": "  "},
    ]
    out = behavior.describe(records, replies)
    assert out["replies"] == 2 and math.isclose(out["words"], 2.5)
    assert math.isclose(out["failures"]["R7_never_asks_after_jargon"], 0.5)
