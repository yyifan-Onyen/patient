import random
from collections import Counter

import pytest
import torch

from ocd_bench.spec import NULL
from patientrsi import data, merge
from patientrsi.protocol import BATCH, CONFIG, LINES, SEED, STEPS, TRAINING, UPDATES, K, epochs, schedule


def test_every_method_gets_the_same_number_of_replies():
    assert BATCH == 256 and UPDATES == 800 and STEPS * LINES * K == UPDATES * BATCH == 204_800
    assert all(BATCH % m == 0 for m in CONFIG["memory"]["micro"].values())


def test_epochs_repeat_only_after_a_full_pass():
    out = epochs(list(range(10)), 25, random.Random(1))
    assert sorted(out[:10]) == sorted(out[10:20]) == list(range(10)) and out[:10] != out[10:20]
    assert epochs(list(range(10)), 25, random.Random(1)) == out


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
    out = merge.add(one, two, merge.WEIGHTS.values())
    assert out["x.lora_A.weight"].shape == (8, 6)
    assert torch.allclose(update(out), 0.5 * update(one) + 0.75 * update(two), atol=1e-5)
    with pytest.raises(ValueError, match="layers"):
        merge.add(one, {}, (1, 1))


def test_schedule_mixes_the_practices_evenly():
    cards, pairs = schedule(SEED)
    families = Counter(it["family"] for it in pairs)
    assert len(pairs) == STEPS * LINES // 2 == 12_800 and families.pop(NULL) == TRAINING["nulls"] * len(pairs)
    # equal up to one contrast in every block
    assert len(families) == 6 and max(families.values()) - min(families.values()) <= STEPS // TRAINING["block"]
    uses = Counter(it["item_id"] for it in pairs)
    assert max(uses.values()) <= 4 and all(it["patient_id"] in cards for it in pairs)
    assert schedule(SEED)[1] == pairs != schedule(SEED + 1)[1]
    longer = schedule(SEED, 2 * STEPS)[1]
    assert len(longer) == 2 * len(pairs) and longer[: len(pairs)] == pairs and longer[len(pairs) :] != pairs
    assert schedule(SEED, 2)[1] == pairs[:LINES] and schedule(SEED, TRAINING["block"])[1] == pairs[:6400]
