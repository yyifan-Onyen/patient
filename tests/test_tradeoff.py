from analysis.cross import FOUR, OLD
from analysis.tradeoff import accuracies, draw, group


def test_every_run_gets_its_own_accuracy():
    main = {f"{p}, new": dict(seeds=[1.0, 2.0, 3.0]) for p in ("SFT", "DPO", "Vanilla GRPO")}
    main["Untrained, new"] = dict(seeds=[57.0])
    single = {"Untrained, new": dict(mean=57.0), "soft50-20261207, new": dict(mean=40.0)}
    single["soft50-20261207, trained"] = dict(mean=9.0)
    got = accuracies(main, single)
    assert got[OLD, "base"] == 57.0 and got[OLD, "dpo-20261208"] == 2.0
    assert got[FOUR, "soft50-20261207"] == 40.0 and (FOUR, "Untrained") not in got


def test_strengths_share_one_mark(tmp_path):
    assert group("kl05-20261207") == group("kl25-20261208") == "kl"
    assert group("vanilla_branch-20261207") == "vanilla_branch" and group("base") == "base"
    draw([("base", 65, 57), ("vanilla-20261207", 92, 30), ("soft50-20261207", 80, 45)], tmp_path / "x.pdf")
    assert (tmp_path / "x.pdf").stat().st_size > 1000
