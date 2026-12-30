import numpy as np
import pytest

from analysis import coin
from analysis.coin import ceiling, compare, crossed, matching, mixed, toss
from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, direction


def rows(right):
    out = []
    for f in FAMILIES:
        s = direction(f)
        a, b = ([1] * 8, [0] * 8) if right == (s > 0) else ([0] * 8, [1] * 8)
        out.append(dict(patient_id="p", family=f, base_family=f, m_a=a, m_b=b, ps=metrics.ps(a, b, s)))
    return out


def test_the_coin_ends_at_both_policies_and_uses_pairs_from_both():
    parts = crossed(rows(True), rows(False))
    assert toss(parts, 1) == {"p": 1} and toss(parts, 0) == {"p": 0}
    # A reply of one policy against one of the other gives equal marks on both lines, which counts half.
    assert toss(parts, 0.5)["p"] == pytest.approx(0.5)
    assert matching(parts, 0.75) == pytest.approx(0.75, abs=0.002)


def test_manner_is_read_at_the_same_reaction():
    parts = crossed(rows(True), rows(False))
    got = compare(parts, [{"p": 0.3}, {"p": 0.7}], dict(DA=0.75))
    assert got["manner"] == pytest.approx(0.4, abs=0.002)
    assert compare(crossed(rows(False), rows(False)), [{"p": 0.3}] * 2, dict(DA=0.75)) is None


def test_a_coin_never_carries_more_information_than_the_mean_of_its_policies():
    rng = np.random.default_rng(0)
    one, two = rng.dirichlet(np.ones(6), size=(2, 4))  # four manners, six possible replies

    def information(channel):
        return float((channel * np.log2(channel / channel.mean(0))).sum(1).mean())

    for p in (0.2, 0.5, 0.9):
        bound, d = ceiling([[information(one)] * 3, [information(two)] * 3], p, [1.0, 1.0, 1.0])
        assert information(p * one + (1 - p) * two) <= bound + 1e-12
        assert d["delta"] == pytest.approx(1 - bound)


def test_a_coin_draws_every_reply_from_one_of_the_two_policies():
    one, two = ([dict(patient=i // 4, text=f"{w}{i}") for i in range(400)] for w in "ab")
    got = mixed(one, two, 0.25, 0)
    assert all(g in (a, b) for g, a, b in zip(got, one, two, strict=True))
    assert 0.15 < np.mean([g["text"][0] == "a" for g in got]) < 0.35
    with pytest.raises(ValueError):
        mixed(one, two[::-1], 0.25, 0)


def test_fresh_triples_pair_each_sum_with_its_own_parts():
    rows = coin.triples("4B", "dev", fresh=True)
    assert len(rows) == 6
    for seed, ((_, vanilla), (_, other), (_, total)) in rows:
        kind = total.rsplit("-", 1)[0]
        assert vanilla == f"vanilla-{seed}" and total == f"{kind}-{seed}" and other == f"balanced-{coin.FRESH[kind]}"
    assert [p[2][1] for _, p in coin.triples("8B", "test")] == [f"sum50_75-{s}" for s in coin.SEEDS]


def test_the_table_has_one_row_per_sum_and_leaves_out_what_is_not_read():
    a, b = ({f"p{i}": v for i in range(20)} for v in (0.5, 0.4))
    entry = dict(name="sum50_75-20261207", DA=0.88, p=0.7, manner=[a, b], classifier=[b, a], bits={})
    known = dict(entry, bits=dict(trained=dict(sum=1.5, coin=0.9)))
    title = {"4B": ([known], coin.names("4B", "dev")), "8B": ([], coin.names("8B", "dev"))}
    text = "\n".join(coin.table(title))
    assert r"Seed 1 & $88.0$ & $70$ & $50.0$ & $40.0$ & $+10.0$ $[+10.0,+10.0]$ & $40.0$ & $50.0$" in text
    assert r"& $1.50$ & $0.90$ \\" in text and "8B" not in text
    assert r"& -- & -- \\" in "\n".join(coin.table({"4B": ([entry], coin.names("4B", "dev"))}))
    assert sorted(coin.names("4B", "dev", True).values())[0] == "Runs 4 and 2"
