from analysis.unseen_figure import draw, places


def test_every_policy_gets_a_bar_and_sizes_are_apart(tmp_path):
    entry = dict(mean=40.0, ci=[38.0, 42.0])
    got = {
        "4B": {f"{p}, {k}": entry for p in ("Untrained", "SFT", "DPO", "Vanilla GRPO") for k in ("trained", "new")},
        "8B": {f"{p}, {k}": entry for p in ("Untrained", "Vanilla GRPO") for k in ("trained", "new")},
    }
    bars = places(got)
    assert [b[1:] for b in bars][-2:] == [("Untrained", "8B"), ("Vanilla GRPO", "8B")]
    assert bars[4][0] - bars[3][0] > 1
    draw(got, tmp_path / "x.pdf")
    assert (tmp_path / "x.pdf").stat().st_size > 1000
