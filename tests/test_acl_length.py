"""Length bins, windows and group comparisons on invented replies."""

import pytest

from analysis import acl_length


def reply(patient, text, tokens):
    return dict(item_id=f"train-{patient}-R1-1", side=0, text=text, tokens=tokens)


def test_copying_needs_another_patient_in_the_same_window():
    one = {"replies": [reply(1, "Yes.", 3), reply(1, "Yes.", 3), reply(2, "I washed twice today.", 9)]}
    two = {"replies": [reply(3, " Yes. ", 3), reply(3, "No.", 3)]}
    # Repeating oneself is not copying. Surrounding whitespace is ignored.
    assert not any(c for _, c in acl_length.copied({0: one}))
    rows = acl_length.copied({0: one, 1: two})
    assert [c for _, c in rows] == [True, True, False, True, False]
    bins = acl_length.by_length(rows)
    assert bins[1] == dict(share=75.0, n=4) and bins[8] == dict(share=0, n=1) and bins[25] == dict(share=None, n=0)


def test_pairs_weight_patients_equally():
    rows = [("a", 30, 0.2, 0.1), ("a", 30, 0.4, 0.1), ("b", 5, 0.5, 0.3)]
    got = acl_length.pairs(rows)
    assert (got["lines"], got["patients"]) == (3, 2)
    assert got["same"] == pytest.approx(40) and got["other"] == pytest.approx(20) and got["ratio"] == pytest.approx(0.5)


def fake_groups(rows):
    return lambda *_: iter(rows)


def test_counterpart_counts_only_contrasts_with_one_correct_line(monkeypatch):
    good, bad = [1.0] * 8, [1.0] * 7 + [0.0]
    rows = [(True, good + bad, None, None), (True, good + good, None, None), (False, good + bad, None, None)]
    monkeypatch.setattr(acl_length, "groups", fake_groups(rows))
    assert acl_length.counterpart("x") == (1, 3)


def test_length_gap_separates_behavior_from_identity(monkeypatch):
    behavior, equal = [1.0] * 4 + [0.0] * 4, [1.0] * 8
    credited = [1.0] * 4 + [-1.0] * 4 + [-1.0] * 4 + [1.0] * 4
    tokens = [10] * 4 + [12] * 4 + [20] * 4 + [23] * 4
    monkeypatch.setattr(acl_length, "groups", fake_groups([(True, behavior + equal, credited, tokens)]))
    assert acl_length.length_gap("x") == dict(behavior=(-2, 1), identity=(3, 1))
    # A group whose rewards are all equal favors nothing.
    monkeypatch.setattr(acl_length, "groups", fake_groups([(True, equal + equal, [0.0] * 16, tokens)]))
    assert acl_length.length_gap("x") == dict(behavior=(None, 0), identity=(None, 0))
