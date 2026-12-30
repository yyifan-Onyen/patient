import numpy as np
import pytest
import torch

from ocd_bench import readings
from ocd_bench.spec import NULL
from patientrsi import rewards
from patientrsi.protocol import K


def contrast(family, base=None, pole=None):
    return dict(item_id="x", family=family, base_family=base or family, pole=pole)


@pytest.mark.parametrize(
    ("family", "side", "m", "score"),
    [
        ("R1", "a", 0, 0.0),
        ("R1", "a", 1, 0.5),
        ("R1", "a", 5, 1.0),
        ("R1", "b", 1, 0.5),
        ("R5", "a", 1, 1.0),
        ("R5", "b", 1, 0.0),
        ("R6", "a", 0, 0.5),
        ("R6", "b", -1, 1.0),
        ("R7", "a", 1, 0.0),  # asking for an explanation is right only after an unexplained term
        ("R7", "b", 1, 1.0),
        ("R8", "a", 1, 0.0),  # "no, it is 45 minutes" is wrong after an accurate summary
        ("R8", "b", 1, 1.0),
    ],
)
def test_target_depends_on_the_clinician(family, side, m, score):
    assert rewards.target(contrast(family), side, m) == score


def test_both_wordings_of_r0_have_the_same_target():
    for pole, score in (("good", 1.0), ("bad", 0.0)):
        item = contrast(NULL, "R4", pole)
        assert rewards.target(item, "a", 1) == rewards.target(item, "b", 1) == score


def test_reaction_needs_a_reply_that_fits_the_case():
    record = dict(m_a=[1] * K, m_b=[0] * K, faithful=[False] + [True] * (2 * K - 1))
    assert rewards.reaction([contrast("R4")], [record]) == [0.0] + [1.0] * (2 * K - 1)


@pytest.mark.parametrize(
    ("text", "case", "checked", "unchecked"),
    [("Yes.", "OK", 1.0, 1.0), ("Yes.", "PROBLEM", 0.0, 1.0), ("", "OK", 0.0, 0.0)],
)
def test_reward_of_one_reply(text, case, checked, unchecked):
    item, reply = contrast("R4"), dict(text=text, finish="stop")
    key = readings.reading("R4")
    answers = {("hidden:1" if key == "hidden" else key): "YES", "fidelity": case}
    assert rewards.react(item, "a", reply, answers) == checked
    assert rewards.react(item, "a", reply, answers, check=False) == unchecked


def test_identity_never_outranks_reaction():
    reactions = [1.0] * (K - 1) + [0.5]
    scores = [rewards.identity(r, s) for r, s in zip(reactions, [0.0] * (K - 1) + [1.0], strict=True)]
    assert min(scores[:-1]) >= sum(scores) / K > scores[-1]
    assert rewards.identity(0.0, 1.0) == 0.0 and rewards.identity(1.0, 1.0) == 1.0


def test_reaction_is_recovered_from_the_identity_reward():
    levels = torch.tensor([0.0, 0.5, 1.0])
    for s in (0.0, 0.5, 1.0):
        assert torch.equal(rewards.reactions(rewards.identity(levels, s)), levels)


def test_advantages_are_halved_where_only_identity_differs():
    from patientrsi.plugin import identity_advantages

    reactions = torch.tensor([1.0] * K + [0.0] * (K - 1) + [1.0] + [0.0] * K)
    scores = rewards.identity(reactions, torch.arange(3 * K) % K / K)
    order = torch.randperm(3 * K, generator=torch.Generator().manual_seed(0))
    tokens, mask = torch.zeros(3 * K, 5), torch.ones(3 * K, 5)
    tokens[:, -1] = scores
    out, _ = identity_advantages(tokens[order], mask, np.repeat(["x", "y", "z"], K)[order.numpy()])
    tied, apart, zero = out[order.argsort()][:, 0].split(K)
    assert tied.sum().item() == pytest.approx(0, abs=1e-4) and apart.sum().item() == pytest.approx(0, abs=1e-4)
    assert tied.square().sum().item() == pytest.approx((K - 1) / 4, rel=0.05)
    assert apart.square().sum().item() == pytest.approx(K - 1, rel=0.05)
    assert not zero.any()
