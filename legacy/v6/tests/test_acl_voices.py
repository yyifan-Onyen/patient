import numpy as np

from analysis import acl_voices as av


def test_information_is_zero_for_one_voice_and_two_bits_for_four():
    same = np.tile([600, 250, 100, 50], (4, 1))
    assert abs(av.information(same)) < 0.002  # a favored answer earns nothing
    assert av.recognized(same) == 25
    assert abs(av.information(np.eye(4) * 1000) - 2) < 0.002


def test_bias_correction_centers_the_null():
    rng = np.random.default_rng(1)
    null = [av.information(rng.multinomial(300, [0.6, 0.25, 0.1, 0.05], 4)) for _ in range(400)]
    assert abs(np.mean(null)) < 0.0007


def test_summary_resamples_patients_within_manner():
    style = np.repeat(range(4), 10)
    table = np.eye(4)[style] * 12
    s = av.summarize(table, style, rounds=50)
    assert s["recognized"] == 100 and s["recognized_ci"] == [100, 100] and s["patients"] == 40 and s["replies"] == 480


def test_seeds_are_reported_as_a_range_and_a_favored_answer_lowers_the_ceiling():
    assert av.bits(dict(information=0.174, seeds=[0.174])) == "0.174 bit"
    assert av.bits(dict(information=0.007, seeds=[0.0203, 0.003, 0.005])) == "0.003 to 0.020 bit"
    assert av.entropy(np.ones((4, 4))) == 2 and av.entropy(np.tile([97, 1, 1, 1], (4, 1))) < 0.25
