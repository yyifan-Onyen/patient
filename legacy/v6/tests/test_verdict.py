"""The preset rules: when a run lost the voice, and when a KL strength passes."""

import pytest

from analysis.verdict import judge, lower, strength

BASE = {str(i): 0.4 + 0.01 * (i % 5) for i in range(60)}


def shifted(by):
    return {p: v + by for p, v in BASE.items()}


def test_lost_needs_both_the_reader_and_the_classifier():
    assert judge(shifted(-0.1), BASE, 40.0, 60.0)["lost"]
    assert not judge(shifted(-0.1), BASE, 61.0, 60.0)["lost"]
    assert not judge(shifted(0.1), BASE, 40.0, 60.0)["lost"]


def test_an_interval_that_reaches_zero_is_not_a_loss():
    noisy = {p: v + (0.5 if i % 2 else -0.52) for i, (p, v) in enumerate(BASE.items())}
    r = judge(noisy, BASE, 40.0, 60.0)
    assert r["delta"] < 0 < r["ci"][1] and not r["lost"]


@pytest.mark.parametrize(("k", "n", "bound"), [(9, 9, 72), (8, 9, 57), (7, 9, 45), (5, 5, 55), (4, 5, 34), (0, 5, 0)])
def test_bounds_written_in_the_log(k, n, bound):
    assert round(100 * lower(k, n)) == bound


def test_each_condition_of_a_strength_can_fail_alone():
    run = lambda da, manner, lost=False: dict(DA=da, manner=manner, lost=lost)  # noqa: E731
    vanilla = [0.92] * 6
    assert strength([run(0.88, 0.40)] * 3, vanilla, 0.419)["passed"]
    assert not strength([run(0.86, 0.40)] * 3, vanilla, 0.419)["reaction"]
    assert not strength([run(0.88, 0.38)] * 3, vanilla, 0.419)["voice"]
    assert not strength([run(0.88, 0.40)] * 2 + [run(0.88, 0.40, True)], vanilla, 0.419)["no_loss"]
