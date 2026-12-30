import pytest
import torch

from analysis import soup
from analysis.new_seeds import NEW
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
    assert [r.parent.name for r in runs] == [f"vanilla-{SEEDS[1]}", f"balanced-{SEEDS[1]}"] and weights == WEIGHTS[
        "sum75_50"
    ]
    pairs = [sorted(r.parent.name for r in sources("pair", s)[0]) for s in SEEDS]
    assert len({tuple(p) for p in pairs}) == 3 and all(n.startswith("vanilla-") for p in pairs for n in p)


def test_fresh_sums_use_no_run_that_chose_the_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(soup, "CKPT", tmp_path / soup.FOUR)
    used = set()
    for kind in soup.FRESH:
        for seed in NEW:
            runs, weights = sources(kind, seed)
            assert weights == WEIGHTS["sum50_75"] and runs[0].parent == tmp_path / soup.FOUR / f"vanilla-{seed}"
            used |= {r.parent.name for r in runs}
    assert len(used) == 5 and not used & {f"{k}-{SEEDS[0]}" for k in ("vanilla", "balanced")}


def test_at_8b_both_updates_come_from_the_8b_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(soup, "CKPT", tmp_path / soup.EIGHT)
    for kind, other in (("sum50_75", "balanced"), ("early50_75", "ranked")):
        runs, weights = sources(kind, SEEDS[0])
        assert [r.parent for r in runs] == [tmp_path / soup.EIGHT / f"{k}-{SEEDS[0]}" for k in ("vanilla", other)]
        assert weights == WEIGHTS["sum50_75"]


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


@pytest.mark.parametrize(("run", "read"), [(run, read) for read, run in soup.SEALED.items()])
def test_a_policy_is_copied_unchanged_into_the_folder_of_the_test_reading(monkeypatch, tmp_path, run, read):
    name = f"sum50_75-{SEEDS[0]}"
    made = tmp_path / "ckpt" / run / name / f"checkpoint-{soup.STEPS}"
    made.mkdir(parents=True)
    for file in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
        (made / file).write_text(file)
    monkeypatch.setattr(soup, "CKPT", tmp_path / "ckpt" / read)
    monkeypatch.setattr(soup, "ROOT", tmp_path / "runs" / read)
    with pytest.raises(SystemExit):
        soup.adopt(name)
    done = tmp_path / "runs" / run / name / "done.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    soup.adopt(name)
    copy = tmp_path / "ckpt" / read / name / f"checkpoint-{soup.STEPS}"
    assert sorted(p.name for p in copy.iterdir()) == sorted(p.name for p in made.iterdir())
    assert all(p.read_bytes() == (made / p.name).read_bytes() for p in copy.iterdir())
    with pytest.raises(FileExistsError):
        soup.adopt(name)
