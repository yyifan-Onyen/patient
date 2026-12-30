import pytest

from analysis.price import compare, rate, table


def run(voice, reaction, select_voice, select_reaction):
    """Two windows of two groups, one per patient."""
    return [
        dict(
            who=["a", "b"],
            level=dict(fixed=v, refitted=v, reaction=r),
            select=dict(fixed=[select_voice] * 2, refitted=[select_voice] * 2, reaction=[select_reaction] * 2),
        )
        for v, r in zip(voice, reaction, strict=True)
    ]


def test_a_voice_that_moves_like_the_reaction_is_explained_by_selection():
    one = run((0.6, 0.5), (0.5, 0.7), -0.05, 0.1)
    exchange = rate([one])
    assert exchange == pytest.approx(2.0)
    found = compare(one, exchange)["fixed"]
    assert found["selected"][0] == pytest.approx(-10) and found["observed"] == pytest.approx(-10)


def test_a_voice_that_is_lost_without_selection_is_not():
    found = compare(run((0.6, 0.4), (0.5, 0.7), 0.0, 0.1), 2.0)
    assert found["refitted"]["selected"] == [0, 0, 0] and found["refitted"]["observed"] == pytest.approx(-20)
    start = r"Vanilla & 1 & $+0.0\,{\scriptstyle[0.0,0.0]}$ & $-20.0$"
    assert any(line.startswith(start) for line in table({"Vanilla": [found]}))
