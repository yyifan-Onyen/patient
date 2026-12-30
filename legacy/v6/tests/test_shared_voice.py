import numpy as np

from analysis.shared_voice import ORDER, confusion, matched, table


def test_the_confusion_has_a_row_per_assigned_manner():
    said = ["direct", "direct", "reserved", "irritable", "pleasing"]
    replies = [dict(manner=m, side="a") for m in said]
    sounds = ["direct", "pleasing", "pleasing", "pleasing", "pleasing"]
    scores = [{f"{m}|a": -1.0 if m == s else -2.0 for m in ORDER} for s in sounds]
    found = np.array(confusion(replies, scores))
    assert found[ORDER.index("direct")][ORDER.index("direct")] == 50
    assert found[ORDER.index("reserved")][ORDER.index("pleasing")] == 100
    assert (found.sum(1) == 100).all()


def test_the_table_marks_the_prevailing_manner_and_leaves_out_what_is_not_scored():
    shared = [[10, 10, 60, 20]] * 4
    even = (np.eye(4) * 80 + 5).tolist()
    lines = table({"Untrained": (even, even), "Seed 1": (None, shared)})
    assert r"Seed 1 & -- & -- & -- & -- & -- & $10$ & $10$ & \textbf{60} & $20$ & $25$ \\" in lines
    assert r"Untrained & $25$ & $25$ & $25$ & $25$ & $85$ & $25$ & $25$ & $25$ & $25$ & $85$ \\" in lines


def test_replies_are_compared_with_untrained_ones_of_the_same_length():
    def rows(words, sound):
        replies = [dict(side="a", text="word " * n) for n in words]
        return replies, [{f"{m}|a": -1.0 if m == s else -2.0 for m in ORDER} for s in sound]

    base = rows([10, 10, 50, 50], ["direct", "reserved", "pleasing", "pleasing"])
    trained = rows([3, 10, 12, 14], ["direct", "reserved", "reserved", "reserved"])
    own, expected = matched(*trained, *base)
    assert own[ORDER.index("reserved")] == 100  # the reply of three words is left out
    assert expected[ORDER.index("reserved")] == 50 and expected[ORDER.index("pleasing")] == 0
