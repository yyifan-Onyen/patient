"""Shuffling keeps the rewards of every group, moves them at random and repeats after a restart."""

from collections import Counter

import numpy as np

from analysis import placebo
from patientrsi.protocol import K

REWARD = [1.0] * 3 + [0.0] * (K - 3) + [1.0] * K


def test_groups_keep_their_rewards():
    f = placebo.shuffled(lambda *a, **k: list(REWARD), 7)
    out = [f("vanilla", {"item_id": f"i{n}"}, None, None) for n in range(400)]
    assert all(Counter(x[:K]) == Counter(REWARD[:K]) and x[K:] == REWARD[K:] for x in out)
    share = np.mean([x[:K] for x in out], axis=0)
    assert np.abs(share - 3 / K).max() < 0.1  # every place is rewarded equally often
    assert out[3] == f("vanilla", {"item_id": "i3"}, None, None) and len({tuple(x[:K]) for x in out}) > 20


def test_the_trainer_meets_the_shuffled_rewards(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(placebo, "ROOT", tmp_path)
    monkeypatch.setattr(placebo, "CONFIG", {"run": "cross-4b"})
    monkeypatch.setattr(placebo.online, "credit", lambda *a, **k: list(REWARD))
    monkeypatch.setattr(
        placebo.train,
        "train",
        lambda *a, **k: seen.append((a, k, placebo.online.credit("vanilla", {"item_id": "x"}, None, None))),
    )
    placebo.main(["--seed", "20261208"])
    (args, options, got) = seen[0]
    assert args == ("vanilla", 20261208) and options == dict(micro=4, tag="shuffled-20261208")
    assert Counter(got[:K]) == Counter(REWARD[:K]) and got != REWARD
