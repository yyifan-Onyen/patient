"""Each strength reaches the trainer and is stored next to its run."""

import json

import pytest

from analysis import tether


@pytest.mark.parametrize(("name", "beta"), [("kl01", 0.01), ("kl02", 0.02), ("kl05", 0.05)])
def test_strength_is_set_and_recorded(monkeypatch, tmp_path, name, beta):
    exp, calls = {"kl": 9.0}, []
    monkeypatch.setattr(tether, "EXP", exp)
    monkeypatch.setattr(tether, "ROOT", tmp_path)
    monkeypatch.setattr(tether, "CONFIG", {"run": "cross-4b"})
    monkeypatch.setattr(tether.train, "train", lambda *a, **k: calls.append((a, k, exp["kl"])))
    tether.main([name, "--seed", "20261208"])
    assert calls == [(("vanilla_kl", 20261208), dict(micro=4, tag=f"{name}-20261208"), beta)]
    assert json.loads((tmp_path / f"{name}-20261208/recipe.json").read_text())["result"]["kl"] == beta


def test_the_trainer_reads_the_strength_from_the_same_object():
    assert tether.EXP is tether.train.EXP


def test_the_confirmation_seeds_are_those_of_the_new_vanilla_runs(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(tether, "EXP", {})
    monkeypatch.setattr(tether, "ROOT", tmp_path)
    monkeypatch.setattr(tether, "CONFIG", {"run": "cross-4b"})
    monkeypatch.setattr(tether.train, "train", lambda method, seed, **k: calls.append(seed))
    for seed in tether.NEW:
        tether.main(["kl05", "--seed", str(seed)])
    assert calls == [20261210, 20261211, 20261212]


def test_other_folders_are_refused(monkeypatch):
    monkeypatch.setattr(tether, "CONFIG", {"run": "acl21"})
    with pytest.raises(SystemExit):
        tether.main(["kl05"])


@pytest.mark.parametrize(("run", "micro"), [("cross-4b", 4), ("cross-8b", 1)])
def test_batches_match_the_vanilla_runs_of_that_size(monkeypatch, tmp_path, run, micro):
    calls = []
    monkeypatch.setattr(tether, "EXP", {})
    monkeypatch.setattr(tether, "ROOT", tmp_path)
    monkeypatch.setattr(tether, "CONFIG", {"run": run})
    monkeypatch.setattr(tether.train, "train", lambda *a, **k: calls.append(k["micro"]))
    tether.main(["kl01"])
    assert calls == [micro]
