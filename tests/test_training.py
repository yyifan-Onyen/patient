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


def test_dpo_loss_is_the_log_sigmoid_of_the_margin_over_the_reference():
    from patientrsi.preference import dpo_loss, likelihoods

    prompts, replies = (3, 2, 4, 1), (2, 3, 1, 2)
    mask = [torch.tensor([0] * p + [1] * r) for p, r in zip(prompts, replies, strict=True)]
    rng = torch.Generator().manual_seed(3)
    logs = [-torch.rand(len(m), generator=rng) for m in mask]
    # position i holds the log-probability of token i + 1, so the reply begins one position early
    want = torch.stack([x[p - 1 : p - 1 + r].sum() for x, p, r in zip(logs, prompts, replies, strict=True)])

    def nested(parts):
        return torch.nested.as_nested_tensor(parts, layout=torch.jagged)

    assert torch.allclose(likelihoods(nested(logs), nested(mask)), want)
    reference = torch.tensor([-1.0, -2.0, -0.5, -0.25])
    data = dict(loss_mask=nested(mask), reference=nested(list(reference.view(-1, 1))))
    loss, _ = dpo_loss(dict(log_probs=nested(logs)), data, beta=0.1, pairs=2)
    margin = (want - reference).view(2, 2)
    assert torch.allclose(loss, -torch.log(torch.sigmoid(0.1 * (margin[:, 0] - margin[:, 1]))).mean())


def test_an_update_of_dpo_keeps_the_two_replies_of_a_pair_together(tmp_path):
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator

    from patientrsi.plugin import Pairs
    from patientrsi.preference import PreferenceTrainer
    from patientrsi.train import table

    rows = [dict(pair=5 * (n % 2), prompt=[7] * 3, chosen=[1, 2], rejected=[3]) for n in range(4)]
    examples = Pairs(table(tmp_path / "pairs.parquet", rows))
    assert [r["pair"] for r in examples.unique()] == [0, 5]
    examples.reference = {0: (-1.0, -2.0), 5: (-3.0, -4.0)}
    trainer = object.__new__(PreferenceTrainer)
    trainer.collate_fn = SFTTensorCollator(DatasetPadMode.NO_PADDING)
    batch = trainer.collate([examples[0], examples[1]])
    assert [x.tolist() for x in batch["input_ids"].unbind()] == [[7, 7, 7, 1, 2], [7, 7, 7, 3]] * 2
    assert batch["reference"].values().tolist() == [-1.0, -2.0, -3.0, -4.0]
