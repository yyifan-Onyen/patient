"""New seeds reach the trainer with the recipe of the first ones and only in the right folder."""

import pytest

from analysis import new_seeds


def test_the_seed_is_allowed_here_and_the_recipe_is_fixed(monkeypatch):
    seeds, calls = [1], []
    monkeypatch.setattr(new_seeds, "SEEDS", seeds)
    monkeypatch.setattr(new_seeds.cli, "main", calls.append)
    monkeypatch.setattr(new_seeds, "CONFIG", {"run": "cross-4b"})
    new_seeds.main(["20261211"])
    assert seeds == [1, 20261211]
    assert calls == [["train", "vanilla", "--seed", "20261211", "--micro", "4"]]


def test_other_folders_and_known_seeds_are_refused(monkeypatch):
    monkeypatch.setattr(new_seeds, "CONFIG", {"run": "acl21"})
    with pytest.raises(SystemExit):
        new_seeds.main(["20261210"])
    with pytest.raises(SystemExit):
        new_seeds.main(["20261207"])
