from analysis.acl_silent import kind


def test_only_unequal_rewards_give_a_gradient():
    assert kind([1, 1, 1]) == "all full"
    assert kind([0.5, 0.5]) == "all partial"
    assert kind([0.0, 0.0]) == "all zero"
    assert kind([1, 1, 0.5]) == "unequal"
