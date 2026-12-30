"""Times and checkpoints of a run that continues another run."""

import json

import pytest

from analysis import acl_diagnostics as d
from analysis import acl_figures as figures


def draws(folder, steps, **times):
    (folder / "draws").mkdir(parents=True)
    for i in steps:
        (folder / "draws" / f"{i:03}.json").write_text(json.dumps(dict(replies=[0] * d.BATCH, **times)))


def test_a_continued_run_adds_the_updates_before_the_branch(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "locate", lambda name: (tmp_path, name))
    before = dict(startup=20.0, other_training=1250.0)
    monkeypatch.setattr(d, "policy_times", lambda name: before)
    draws(tmp_path / "vanilla-1", range(75), generation=1.0, judging=2.0)
    draws(tmp_path / "staged-1", range(75, d.STEPS), generation=1.0, judging=2.0, speaking=3.0)
    done = dict(method="staged", seed=1, steps=d.STEPS, start=0.0, ready=10.0, total_seconds=1000.0)
    done["origin"] = dict(run="acl21", name="vanilla-1", step=75)
    (tmp_path / "staged-1/done.json").write_text(json.dumps(done))
    out = d.continued_times("staged-1", "vanilla-1")
    assert out["startup"] == 30 and out["generation"] == d.STEPS
    assert out["judging"] == 75 * 2 + 50 * 5
    # Its own clock is 1,000 s, of which 10 start it, 50 sample and 250 score. Vanilla adds 75 of 125 updates.
    assert out["other_training"] == 1000 - 10 - 50 - 250 + 1250 * 75 / 125
    with pytest.raises(ValueError):
        d.continued_times("staged-1", "vanilla-2")


def test_curve_reads_vanilla_up_to_the_branch():
    assert figures.checkpoint(figures.OURS, 1, 75) == "vanilla-1@75"
    assert figures.checkpoint(figures.OURS, 1, 100) == f"{figures.OURS}-1@100"
    assert figures.checkpoint("dpo", 1, 25) == "dpo-1@25"
