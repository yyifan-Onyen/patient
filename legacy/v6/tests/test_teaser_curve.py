import numpy as np

from analysis.teaser_curve import UPDATES, draw, series


def test_every_seed_starts_from_the_untrained_model_and_the_figure_is_written(tmp_path):
    seen = []

    def read(name):
        seen.append(name)
        return 60.0 if name == "base" else 40.0

    reaction, voice = series(read, read)
    assert reaction.shape == voice.shape == (3, len(UPDATES))
    assert (reaction[:, 0] == 60).all() and (reaction[:, 1:] == 40).all()
    assert "vanilla-20261207@50" in seen and "vanilla-20261209" in seen
    draw(np.array(reaction), np.array(voice), tmp_path / "curve.pdf")
    assert (tmp_path / "curve.pdf").stat().st_size > 1000
