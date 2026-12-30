import numpy as np
import pytest

from analysis import cross_change
from analysis.cross_change import MINIMUM, compared


def people(words, value, patients=10, each=6):
    return [(f"p{i}", words, value, value, value, value) for i in range(patients) for _ in range(each)]


def test_a_difference_that_is_only_length_disappears_at_equal_length():
    # Long replies are always recognized and short ones never, for both policies.
    reference = people(20, 1) + people(3, 0)
    policy = people(20, 1, each=2) + people(3, 0)
    r = compared(policy, reference, rounds=200)
    assert r["raw"]["manner"] == pytest.approx(0.25 - 0.5) and r["equal"]["manner"] == pytest.approx(0)
    assert r["share"] == 1 and np.allclose(r["equal_ci"]["manner"], 0)


def test_a_loss_within_each_length_stays():
    r = compared(people(20, 0) + people(3, 0), people(20, 1), rounds=200)
    # The reference has no short reply, so half of the policy's replies cannot be compared.
    assert r["equal"]["joint"] == pytest.approx(-1) and r["share"] == 0.5


def test_bins_need_enough_reference_replies():
    few = people(3, 1, patients=1, each=MINIMUM - 1)
    r = compared(people(20, 1) + people(3, 0), people(20, 1) + few, rounds=50)
    assert r["share"] == 0.5 and r["equal"]["case"] == pytest.approx(0)


def test_missing_readings_stay_pending(monkeypatch):
    monkeypatch.setattr(cross_change, "replies", lambda name, split, reader="J14": None)
    assert cross_change.row("x", ["a/b"], ["a/base"], "dev").count(r"\pending") == 10
    assert "marks readings we do not have" in "".join(cross_change.table(cross_change.rows()))
