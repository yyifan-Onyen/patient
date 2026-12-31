import pytest

from ocd_bench import metrics

FAMS = ("R1", "R4", "R5", "R6", "R7", "R8")


def test_ps_counts_ties_half_and_respects_direction():
    assert metrics.ps([1, 1], [0, 0], 1) == 1.0
    assert metrics.ps([1, 1], [0, 0], -1) == 0.0
    assert metrics.ps([1, 0], [1, 0], 1) == 0.5
    # 2x2: (1>0)=1, (1=1)=.5, (0=0)=.5, (0<1)=0 -> 2/4
    assert metrics.ps([1, 0], [0, 1], 1) == 0.5
    assert metrics.ps([2], [0, 1, 2], 1) == pytest.approx((1 + 1 + 0.5) / 3)


def test_win_rates_average_to_ps():
    m_a, m_b = [2, 0, 1, 1], [0, 0, 1, 3]
    u, u_prime = metrics.win_rates(m_a, m_b, 1)
    assert sum(u) / len(u) == pytest.approx(metrics.ps(m_a, m_b, 1))
    assert sum(u_prime) / len(u_prime) == pytest.approx(metrics.ps(m_a, m_b, 1))
    # the bad-side reply with metric 3 is beaten by no a-side reply
    assert u_prime[3] == 0.0
    assert u_prime[0] == pytest.approx((1 + 0.5 + 1 + 1) / 4)


def _rec(fam, pid, value, **extra):
    return {"family": fam, "patient_id": pid, "ps": value, "m_a": [1], "m_b": [0], "faithful": [True, True], **extra}


def test_da_averages_within_patient_then_family_then_equally():
    recs = [_rec(f, "p1", 1.0) for f in FAMS] + [_rec(f, "p2", 0.5) for f in FAMS]
    recs.append(_rec("R1", "p1", 0.0))  # p1 R1 -> 0.5; R1 mean (0.5 + 0.5) / 2
    per = metrics.family_ps(recs)
    assert per["R1"] == pytest.approx(0.5)
    assert per["R4"] == pytest.approx(0.75)
    assert metrics.da(recs) == pytest.approx((0.5 + 0.75 * 5) / 6)


def test_da_needs_all_families():
    with pytest.raises(ValueError):
        metrics.da([_rec("R1", "p1", 0.5)])


def test_eta_is_quantile_of_absolute_deviation_and_or_uses_it():
    split = [0.5, 0.55, 0.45, 0.6, 0.4, 0.5, 0.5, 0.5, 0.52, 0.48]
    threshold = metrics.eta(split, 0.95)
    deviations = sorted(abs(p - 0.5) for p in split)
    assert threshold == pytest.approx(metrics.quantile(deviations, 0.95))
    assert 0.05 <= threshold <= 0.1
    nulls = [_rec("R0", "p1", 0.5), _rec("R0", "p2", 0.9), _rec("R0", "p3", 0.55)]
    assert metrics.over_reaction(nulls, threshold) == pytest.approx(1 / 3)


def test_quantile_interpolates_like_numpy():
    assert metrics.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert metrics.quantile([1, 2, 3, 4], 1.0) == 4
    assert metrics.quantile([7], 0.3) == 7
