import pytest
import torch

from ocd_bench.spec import NULL
from patientrsi import data, merge
from patientrsi.protocol import PAIRS, RESPONSES, SEEDS, STEPS, TRAINING, K


def test_every_method_gets_the_same_number_of_replies():
    assert RESPONSES == PAIRS * 2 * K == 256
    assert all(RESPONSES % m == 0 for m in TRAINING["micro"].values())


def test_epochs_repeat_only_after_a_full_pass():
    out = data.epochs(list(range(10)), 25, seed=1)
    assert sorted(out[:10]) == sorted(out[10:20]) == list(range(10)) and out[:10] != out[10:20]
    assert data.epochs(list(range(10)), 25, seed=1) == out


def test_pick_takes_the_widest_gap_and_a_finished_loser():
    replies = [dict(text=str(i), finish="stop") for i in range(K)]
    replies[1]["finish"] = "length"
    scores = [0.5, 0.0, 0.5, 1.0, 0.5, 1.0, 0.5, 0.5]
    assert data.pick(replies, scores) == ("3", "0")
    assert data.pick(replies, [1.0] * K) is None


def test_merged_update_is_the_weighted_sum():
    def lora(seed):
        g = torch.Generator().manual_seed(seed)
        return {"x.lora_A.weight": torch.randn(4, 6, generator=g), "x.lora_B.weight": torch.randn(5, 4, generator=g)}

    def update(x):
        return x["x.lora_B.weight"] @ x["x.lora_A.weight"]

    one, two = lora(1), lora(2)
    out = merge.add(one, two, merge.WEIGHTS["merged"])
    assert out["x.lora_A.weight"].shape == (8, 6)
    assert torch.allclose(update(out), 0.5 * update(one) + 0.75 * update(two), atol=1e-5)
    with pytest.raises(ValueError, match="layers"):
        merge.add(one, {}, (1, 1))


def test_parts_of_the_merged_policies():
    assert merge.parts("merged", SEEDS[0]) == (f"reaction-{SEEDS[0]}", f"identity-{SEEDS[0]}")
    assert merge.parts("half", SEEDS[-1]) == (f"reaction-{SEEDS[-1]}", f"reaction-{SEEDS[0]}")


def test_schedule_mixes_the_practices_evenly():
    from patientrsi.protocol import schedule

    cards, pairs = schedule(SEEDS[0])
    families = [it["family"] for it in pairs]
    assert len(pairs) == STEPS * PAIRS == 2000 and families.count(NULL) == TRAINING["nulls"]
    assert max(map(families.count, set(families) - {NULL})) - min(map(families.count, set(families) - {NULL})) <= 1
    assert len({it["item_id"] for it in pairs}) == len(pairs) and all(it["patient_id"] in cards for it in pairs)
