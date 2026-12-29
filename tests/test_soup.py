import pytest
import torch

from analysis import soup
from analysis.soup import WEIGHTS, add, sources
from patientrsi.protocol import SEEDS


def test_the_sum_adapter_applies_the_weighted_sum_of_both_updates():
    def adapter(seed):
        g = torch.Generator().manual_seed(seed)
        return {"l.lora_A.weight": torch.randn(2, 5, generator=g), "l.lora_B.weight": torch.randn(4, 2, generator=g)}

    one, two = adapter(0), adapter(1)
    got = add(one, two, (0.75, 0.5))
    update = lambda x: x["l.lora_B.weight"] @ x["l.lora_A.weight"]  # noqa: E731
    assert got["l.lora_A.weight"].shape == (4, 5)
    assert torch.allclose(update(got), 0.75 * update(one) + 0.5 * update(two), atol=1e-6)
    with pytest.raises(ValueError):
        add(one, {"m.lora_A.weight": two["l.lora_A.weight"]}, (1, 1))


def test_a_sum_joins_two_rewards_and_a_pair_two_seeds_of_one():
    runs, weights = sources("sum75_50", SEEDS[1])
    assert [r.name for r in runs] == [f"vanilla-{SEEDS[1]}", f"balanced-{SEEDS[1]}"] and weights == WEIGHTS["sum75_50"]
    pairs = [sorted(r.name for r in sources("pair", s)[0]) for s in SEEDS]
    assert len({tuple(p) for p in pairs}) == 3 and all(n.startswith("vanilla-") for p in pairs for n in p)


def test_only_sealed_files_may_be_read_on_the_test_set(monkeypatch, tmp_path):
    files = {"sum50_50-20261207": "a", "pair-20261207": "b"}
    monkeypatch.setattr(soup, "ROOT", tmp_path)
    monkeypatch.setattr(soup.evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(soup.evaluate, "identity", files.get)
    soup.lock(["sum50_50-20261207"], "met the rule")
    assert soup.evaluate.check_policy("test", "sum50_50-20261207") == "a"
    with pytest.raises(ValueError):
        soup.evaluate.check_policy("test", "pair-20261207")
    files["sum50_50-20261207"] = "changed"
    with pytest.raises(ValueError):
        soup.evaluate.check_policy("test", "sum50_50-20261207")
