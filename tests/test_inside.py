"""Variance shares and the probe on states whose parts are known."""

import pytest
import torch

from analysis.inside import measure

MANNERS, SIDES = "wxyz", "ab"


def design(manner, line, noise=0.0, cases=6):
    """One layer. Manner m adds ``manner`` to its own axis, line b adds ``line`` to axis 4, every case has an offset."""
    torch.manual_seed(0)
    rows, states = [], []
    for c in range(cases):
        offset = torch.randn(16)
        for s in SIDES:
            for i, m in enumerate(MANNERS):
                x = offset.clone()
                x[i] += manner
                x[4] += line * (s == "b")
                rows.append(dict(context=f"dev-{c:03d}-R1-1", side=s, manner=m))
                states.append((x + noise * torch.randn(16))[None])
    return torch.stack(states), rows


def test_a_manner_in_the_state_is_found_and_has_its_share():
    got = measure(*design(1.0, 2.0))
    assert got["probe"] == [1.0]
    # Variance between manners: four axes with one of four ones each. Between lines: one axis with 0 and 2.
    assert got["line"][0] / got["manner"][0] == pytest.approx(2.0 / 1.0)
    assert got["manner"][0] * got["total"][0] == pytest.approx(1.0)


def test_a_manner_that_is_absent_is_guessed():
    got = measure(*design(0.0, 2.0, noise=0.5, cases=60))
    assert abs(got["probe"][0] - 0.25) < 0.08


def test_a_weaker_manner_keeps_the_probe_and_loses_its_share():
    strong, weak = (measure(*design(k, 2.0)) for k in (1.0, 0.1))
    assert weak["probe"] == [1.0] and weak["manner"][0] < 0.05 * strong["manner"][0]
