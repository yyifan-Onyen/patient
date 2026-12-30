"""The selection term: its sign, silent groups, and length."""

import numpy as np

from analysis.selection import advantages, at_length, correlation, interval


def test_silent_groups_have_no_advantage_and_others_are_normalized():
    a = advantages([[1, 1, 1, 1], [1, 0, 0, 1]])
    assert not a[0].any() and abs(a[1].mean()) < 1e-12 and a[1][0] > 0 > a[1][1]


def test_sign_of_selection():
    a = advantages([[1, 1, 0, 0]])
    assert correlation(a, np.array([[0.9, 0.9, 0.1, 0.1]])) > 0.99
    assert correlation(a, np.array([[0.1, 0.1, 0.9, 0.9]])) < -0.99


def test_length_is_removed_inside_groups():
    words = np.array([[4, 8, 16, 32], [5, 10, 20, 40]])
    assert np.abs(at_length(0.3 * np.log1p(words), words)).max() < 1e-9


def test_interval_weighs_groups_and_draws_patients():
    m, low, high = interval([1.0, 1.0, 0.0, 0.0], ["a", "a", "b", "b"])
    assert m == 0.5 and low == 0.0 and high == 1.0
