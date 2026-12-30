"""The wording switch for intervention 3 on invented readings."""

import pytest

from analysis import cross_three
from analysis.cross import SEEDS


def reading(level, da=0.9, copy=0.1):
    by = {p: level for p in "abcd"}
    return dict(
        per_patient=dict.fromkeys("abcd", da), DA=da, joint_by=by, manner_by=by, case_by=by, joint=level, manner=level,
        case=level, F=0.04, OR=0.1, copy=copy,
    )  # fmt: skip


def test_the_rule_needs_every_check_against_both_baselines():
    vanilla = {f"vanilla-{s}": reading(0.3, copy=0.3) for s in SEEDS}
    assert cross_three.rule(reading(0.5), vanilla)["proceed"]
    assert not cross_three.rule(reading(0.5, da=0.8), vanilla)["proceed"]
    assert not cross_three.rule(reading(0.5, copy=0.4), vanilla)["proceed"]
    # Better than the mean of all seeds is not enough if the run of the same seed is better.
    vanilla[f"vanilla-{SEEDS[0]}"] = reading(0.6, copy=0.3)
    found = cross_three.rule(reading(0.5), vanilla)
    assert found["all_seeds"]["proceed"] and not found["own_seeds"]["proceed"] and not found["proceed"]
    with pytest.raises(ValueError):
        cross_three.rule(reading(0.5), {})


def test_macros_carry_the_verdict_and_words_follow_the_sign(monkeypatch):
    lines = cross_three.macros({"DA": "88.0"}, [True, False], met=False, extra=False)
    assert lines == [
        r"\threetrue",
        r"\threemetfalse",
        r"\threeworsetrue",
        r"\threesecondfalse",
        r"\newcommand{\threeDA}{88.0}",
    ]
    assert r"\threemettrue" in cross_three.macros({}, [True, True], met=True, extra=True)
    assert [cross_three.loss(x) for x in (-7.44, 1.0, 0.04)] == ["7.4 points less well", "1.0 points better", "as well"]
    monkeypatch.setattr(cross_three, "load", lambda *a: None)
    assert cross_three.collect() == [r"\threefalse"]
