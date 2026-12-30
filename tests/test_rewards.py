import pytest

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
    replies = [dict(text="Yes.", finish="stop")] * (2 * K)
    replies[1] = dict(text="", finish="stop")
    record = dict(
        m_a=[1] * K,
        m_b=[0] * K,
        faithful=[False] + [True] * (2 * K - 1),
        replies_a=list(range(K)),
        replies_b=list(range(K, 2 * K)),
    )
    assert rewards.reaction([contrast("R4")], [record], replies) == [0.0] + [1.0] * (2 * K - 1)
    assert rewards.reaction([contrast("R4")], [record], replies, check=False) == [1.0, 0.0] + [1.0] * (2 * K - 2)


def test_identity_never_outranks_reaction():
    reactions = [1.0] * (K - 1) + [0.5]
    scores = rewards.identity(reactions, [0.0] * (K - 1) + [1.0])
    assert min(scores[:-1]) >= sum(scores) / K > scores[-1]
    assert rewards.identity([0.0, 1.0], [1.0, 1.0]) == [0.0, 1.0]


def test_advantages_are_halved_where_only_identity_differs():
    posteriors = [i / K for i in range(K)]
    reactions = [1.0] * K + [0.0] * (K - 1) + [1.0]
    out = rewards.advantages(rewards.identity(reactions, posteriors * 2), reactions)
    tied, apart = out[:K], out[K:]
    assert sum(tied) == pytest.approx(0) and sum(apart) == pytest.approx(0)
    assert sum(x * x for x in tied) == pytest.approx((K - 1) / 4, rel=0.05)
    assert sum(x * x for x in apart) == pytest.approx(K - 1, rel=0.05)
    assert rewards.advantages([0.0] * K, [0.0] * K) == [0.0] * K
