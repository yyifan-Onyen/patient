import pytest

from analysis.coin import compare, crossed, matching, toss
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
