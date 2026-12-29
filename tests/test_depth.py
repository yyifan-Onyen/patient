"""Leaving out the update of some layers."""

import pytest
import torch

from analysis.depth import FINER, LAYERS, THIRDS, drop


def adapter(n):
    keys = [f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{p}.weight" for i in range(n) for p in "AB"]
    return {k: torch.full((2, 2), float(i + 1)) for i, k in enumerate(keys)}


def test_only_the_chosen_layers_lose_their_update():
    before = adapter(12)
    after = drop(before, range(1, 11))
    assert after.keys() == before.keys()
    for i in range(12):
        a, b = (f"base_model.model.model.layers.{i}.self_attn.q_proj.lora_{p}.weight" for p in "AB")
        assert torch.equal(after[a], before[a])
        assert torch.equal(after[b], before[b] * (i in (0, 11)))
    with pytest.raises(ValueError):
        drop(before, range(10, 14))


def test_the_three_parts_cover_every_layer_once():
    assert sorted(i for part in THIRDS.values() for i in part) == list(range(LAYERS))
    assert sorted(i for part in FINER.values() for i in part) == list(THIRDS["skipmid"])
