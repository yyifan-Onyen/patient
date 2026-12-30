import numpy as np

from analysis.cross import EIGHT, FOUR, OLD
from analysis.tradeoff import accuracies, collect, draw, mixture
from patientrsi.protocol import SEEDS


def test_every_run_gets_its_own_accuracy():
    main = {f"{p}, new": dict(seeds=[1.0, 2.0, 3.0]) for p in ("SFT", "DPO", "Vanilla GRPO")}
    main["Untrained, new"] = dict(seeds=[57.0])
    single = {"Untrained, new": dict(mean=57.0), "soft50-20261207, new": dict(mean=40.0)}
    single["soft50-20261207, trained"] = dict(mean=9.0)
    eight = {"Untrained, new": dict(seeds=[56.0]), "Sum of two updates, new": dict(seeds=[4.0, 5.0, 6.0])}
    got = accuracies(main, single, eight)
    assert (
        got[EIGHT, "base"] == 56.0 and got[EIGHT, "sum50_75-20261209"] == 6.0 and (OLD, "sum50_75-20261209") not in got
    )
    assert got[OLD, "base"] == 57.0 and got[OLD, "dpo-20261208"] == 2.0
    assert got[FOUR, "soft50-20261207"] == 40.0 and (FOUR, "Untrained") not in got


def test_a_policy_appears_only_when_all_seeds_are_read():
    read = lambda run, name, split: None if name == f"sum50_75-{SEEDS[2]}" else dict(DA=0.8, manner=0.4)  # noqa: E731
    got = collect(read)
    assert "sum50_75" not in got and got["base"] == [(80.0, 40.0)] and len(got["vanilla"]) == 3


def test_the_penalty_runs_appear_from_the_first_seed_on():
    read = lambda run, name, split: dict(DA=0.8, manner=0.4) if name == f"kl05-{SEEDS[0]}" else None  # noqa: E731
    assert collect(read) == {"kl05": [(80.0, 40.0)]}


def test_the_coin_starts_at_one_policy_and_ends_at_the_other(tmp_path):
    # A patient whose reaction shows only within one policy: a mixed pair of replies counts half as much.
    parts = [{"p": np.array([0.8, 0.8, 0.8])}, {"p": np.array([0.6, 0.8, 1.0])}]
    curve = mixture(parts, [(0.3, 0.6), (0.3, 0.8)], steps=3)
    assert np.allclose(curve, [(90, 70), (80, 50), (70, 30)])
    draw({"base": [(65, 42)], "vanilla": [(92, 30), (94, 27), (90, 27)]}, curve, tmp_path / "x.pdf")
    assert (tmp_path / "x.pdf").stat().st_size > 1000
