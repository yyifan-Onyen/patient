import numpy as np
import pytest

from analysis.same_replies import bits, compare, method

MANNERS = ("w", "x", "y", "z")
RNG = np.random.default_rng(3)
REPLIES = [
    dict(context=f"dev-{c:03d}-R1-1", manner=m, side=s, tokens=[1])
    for c in range(4)
    for s in "ab"
    for m in MANNERS
    for _ in range(2)
]


def scores(x):
    rows = zip(REPLIES, x, strict=True)
    return [{f"{m}|{r['side']}": float(v) for m, v in zip(MANNERS, row, strict=True)} for r, row in rows]


def test_bits_lie_between_none_and_two():
    assert bits(np.zeros((1, 4)))[0] == pytest.approx(0)
    assert bits(np.array([[0.0, -900, -900, -900]]))[0] == pytest.approx(2)


def test_reweighting_replies_keeps_the_slope_at_one_and_a_blind_policy_has_none():
    before = RNG.normal(size=(len(REPLIES), 4)) - 30
    line = [f"{r['context']}{r['side']}" for r in REPLIES]
    constant = {g: RNG.normal(size=4) for g in set(line)}  # log Z of every manner at this prompt
    chosen = before + RNG.normal(size=(len(REPLIES), 1)) * 5 - np.array([constant[g] for g in line])
    got = compare(REPLIES, scores(before), scores(chosen), rounds=50)
    assert got["slope"] == pytest.approx(1) and got["r"] == pytest.approx(1) and got["ci"] == pytest.approx([1, 1])
    blind = np.repeat(RNG.normal(size=(len(REPLIES), 1)), 4, axis=1)
    got = compare(REPLIES, scores(before), scores(blind), rounds=50)
    assert got["slope"] == pytest.approx(0, abs=1e-9) and got["after"] == pytest.approx(0, abs=1e-9)
    half = compare(REPLIES, scores(before), scores(0.5 * before), rounds=50)
    assert half["slope"] == pytest.approx(0.5) and half["after"] < half["before"]


def test_a_checkpoint_is_not_counted_as_a_finished_run():
    assert method("acl21/vanilla-20261207") == "acl21/vanilla"
    assert method("acl21/vanilla-20261207@50") == "acl21/vanilla@50"
