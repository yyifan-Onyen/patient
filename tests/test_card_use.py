import pytest

from analysis.card_use import OTHERS, swapped, table


def test_the_other_cards_share_dimension_and_manner_but_not_the_case():
    cards = {
        f"p{i}": dict(patient_id=f"p{i}", dimension="x" if i < 6 else "y", style="direct" if i else "pleasing")
        for i in range(12)
    }
    four = swapped(cards, "p0")
    assert list(four) == ["own", *OTHERS] and four["own"] is cards["p0"]
    others = [four[o] for o in OTHERS]
    assert len({c["patient_id"] for c in others} | {"p0"}) == 4
    assert all(c["dimension"] == "x" and c["style"] == "pleasing" for c in others)
    assert swapped(cards, "p0") == four
    with pytest.raises(ValueError):  # too few cases of the dimension
        swapped({k: cards[k] for k in ("p0", "p1", "p2")}, "p0")


def test_the_table_averages_the_scored_seeds():
    run = lambda x: {n: dict(bits=x, observer=50, slope=100 * x, ci=[0, 1]) for n in ("manner", "case")}  # noqa: E731
    lines = table({"Vanilla GRPO": [run(0.2), run(0.4)]})
    assert r"Vanilla GRPO & 2 & $0.30$ & $0.30$ & $50$ & $50$ & $30$ & $30$ \\" in lines
