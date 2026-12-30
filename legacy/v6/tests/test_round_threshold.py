import math

from legacy.v5.patientrsi import resample, scoring


def test_round_threshold_rises_with_rounds_and_current_ps():
    schedule = [0.75, 0.875, 1.0]
    assert scoring.round_threshold(schedule, 1, 0.6) == 0.75
    assert scoring.round_threshold(schedule, 1, 0.92) == 0.92  # never below the current model's level
    assert scoring.round_threshold(schedule, 2, 0.6) == 0.875
    assert scoring.round_threshold(schedule, 5, 0.6) == 1.0  # last value after the schedule ends


def test_reachable_and_side_threshold():
    assert scoring.reachable([0, 0, 1, 1], "a", 1, 0, 1) == 0.75
    assert scoring.reachable([1, 1, 0, 0], "b", 1, 0, 1) == 0.75
    assert scoring.reachable([0, 0, 0, 0], "a", -1, 0, 1) == 0.5
    assert scoring.side_threshold(0.875, 0.75) == 0.75
    assert scoring.side_threshold(0.75, 0.5) is None


def test_contrast_with_threshold_and_short():
    keep_a, keep_b = scoring.select_contrast([0.75, 0.5625, 1.0], [0.6] * 3, [True] * 3, [True] * 3, 2, 0.75, 0.9)
    assert keep_a == [0, 2]
    assert keep_b == []
    assert scoring.short([0.75, 0.5625], [True, True], 0.75, 2)
    assert not scoring.short([0.75, 0.5625], [True, True], None, 2)
    assert not scoring.passes(1.0, math.inf)


def test_side_thresholds_mark_unwinnable_sides():
    items = {"x": {"family": "R7", "base_family": "R7"}, "y": {"family": "R7", "base_family": "R7"}}
    records = [
        {"item_id": "x", "m_a": [0] * 4, "m_b": [0] * 4, "ps": 0.5},
        {"item_id": "y", "m_a": [0, 0, 0, 0], "m_b": [1, 1, 0, 0], "ps": 0.625},
    ]
    taus = resample.side_thresholds(records, items, {"R7": 0.75})
    assert math.isinf(taus[("x", "a")])  # no a-side reply can ask less than "never" (all reference replies 0)
    assert taus[("x", "b")] == 0.75  # a b-side reply that asks for an explanation would win
    assert taus[("y", "a")] == 0.75 and taus[("y", "b")] == 0.75
    replies = [{"text": "ok", "finish": "stop"}] * 8
    for rec in records:
        rec["replies_a"], rec["replies_b"] = [0, 1, 2, 3], [4, 5, 6, 7]
        rec["u_a"], rec["u_b"] = [0.5] * 4, [0.5] * 4
    need = resample.short_sides(records, replies, taus, keep=2)
    assert [(rec["item_id"], side) for rec, side in need] == [("x", "b"), ("y", "a"), ("y", "b")]


def test_absolute_thresholds_rise_with_rounds_and_current_rating():
    items = {"x": {"family": "R7", "base_family": "R7"}, "n": {"family": "R0", "base_family": "R7"}}
    records = [
        {"item_id": "x", "replies_a": [0, 1], "replies_b": [2, 3]},
        {"item_id": "n", "replies_a": [4], "replies_b": [5]},
    ]
    scores = [4.0, 4.0, 5.0, 0.0, 0.0, 0.0]  # 0 = invalid reply (not rated); the null pair is not rated
    taus = resample.absolute_thresholds(records, items, scores, [4, 5, 5], 1)
    assert taus == {"R7": 13 / 3}  # mean rating of the valid replies is above the floor 4
    assert resample.absolute_thresholds(records, items, scores, [4, 5, 5], 2) == {"R7": 5.0}
    sides = resample.absolute_side_thresholds(records, items, {"R7": 5.0})
    assert sides == {("x", "a"): 5.0, ("x", "b"): 5.0}
    replies = [{"text": "ok", "finish": "stop"}] * 6
    need = resample.short_sides(records, replies, sides, keep=1, scores=scores)
    assert [(rec["item_id"], side) for rec, side in need] == [("x", "a")]  # side b has one reply rated 5
