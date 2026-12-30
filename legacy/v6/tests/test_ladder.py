from analysis.ladder import choose

VANILLA = [0.91, 0.91]


def one(da, manner, lost=False):
    return dict(DA=da, manner=manner, lost=lost)


def test_only_a_strength_that_meets_all_three_bounds_goes_on():
    assert choose({"kl01": one(0.90, 0.30), "kl05": one(0.78, 0.42)}, VANILLA, 0.419) is None
    assert choose({"kl01": one(0.90, 0.40, lost=True)}, VANILLA, 0.419) is None
    assert choose({"kl01": one(0.87, 0.39), "kl05": one(0.78, 0.42)}, VANILLA, 0.419) == "kl01"


def test_of_two_that_pass_the_one_with_more_voice_is_chosen():
    assert choose({"kl01": one(0.90, 0.40), "kl02": one(0.87, 0.43)}, VANILLA, 0.419) == "kl02"
