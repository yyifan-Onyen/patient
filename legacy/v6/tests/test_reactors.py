import numpy as np

from analysis.reactors import jackknife, spread, verdict

GROUPS = np.repeat(np.arange(4), 60)


def replies(rates, rng, k=8):
    return rng.binomial(k, rates, size=(len(rates), len(GROUPS)) if np.ndim(rates) < 2 else None) / k


def test_equal_patients_have_no_spread_and_real_differences_are_recovered():
    rng = np.random.default_rng(1)
    flat = np.mean([spread(replies(np.full((12, 240), 0.5), rng), GROUPS) for _ in range(200)], axis=0)
    assert np.all(np.abs(flat[[1, 3]]) < 0.3)
    rates = np.tile(np.array([0.2, 0.4, 0.6, 0.8])[GROUPS], (12, 1))
    found = np.mean([spread(replies(rates, rng), GROUPS) for _ in range(50)], axis=0)
    assert abs(found[0] - 100 * np.std([0.2, 0.4, 0.6, 0.8], ddof=1)) < 1
    assert abs(found[2] - 100 * np.std(rates[0], ddof=1)) < 1


def test_jackknife_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(2)
    rates = np.tile(np.array([0.3, 0.4, 0.6, 0.7])[GROUPS], (12, 1))
    truth = 100 * np.std([0.3, 0.4, 0.6, 0.7], ddof=1)
    hits = 0
    for _ in range(60):
        x = replies(rates, rng)
        _, low, high = jackknife(lambda i, x=x: spread(x[:, i], GROUPS[i]), GROUPS)
        hits += low[0] <= truth <= high[0]
    assert hits >= 52


def test_log_odds_keep_an_equal_effect_that_the_share_loses_near_100():
    rng = np.random.default_rng(3)
    effect = np.array([-0.6, -0.2, 0.2, 0.6])[GROUPS]
    found = []
    for middle in (0.0, 2.5):
        rates = np.tile(1 / (1 + np.exp(-(middle + effect))), (12, 1))
        found.append(np.mean([spread(replies(rates, rng), GROUPS) for _ in range(100)], axis=0))
    assert found[1][1] < 0.6 * found[0][1]
    truth = np.std([-0.6, -0.2, 0.2, 0.6], ddof=1)
    assert abs(found[0][4] - truth) < 0.05 and abs(found[1][4] - truth) < 0.05


def test_the_rule_separates_a_ceiling_from_a_loss():
    def row(low, size, share):
        return [dict(untrained=[9, low, 12], difference=[-5, -8, size]), dict(difference=[-1, -3, share])]

    assert verdict(row(-1, -2, -1)) == "the untrained patients did not differ"
    assert verdict(row(2, 1, -1)) == "no loss of the difference"
    assert verdict(row(2, -2, 1)).startswith("follows")
    assert verdict(row(2, -2, -1)) == "interchangeable"
