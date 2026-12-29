"""Leaving out the update of some layers."""

import pytest
import torch

from analysis.depth import FINER, LAYERS, THIRDS, drop, shares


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


def test_the_size_of_the_update_is_that_of_the_product_of_both_matrices():
    g = torch.Generator().manual_seed(0)
    got, want = {}, dict.fromkeys(THIRDS, 0.0)
    for i in range(LAYERS):
        a, b = torch.randn(2, 5, generator=g), (i + 1) * torch.randn(4, 2, generator=g)
        key = f"base_model.model.model.layers.{i}.mlp.up_proj.lora_%s.weight"
        got |= {key % "A": a, key % "B": b}
        want[next(k for k, v in THIRDS.items() if i in v)] += float((b @ a).square().sum())
    assert shares(got) == pytest.approx({k: v / sum(want.values()) for k, v in want.items()})


def test_the_three_parts_cover_every_layer_once():
    assert sorted(i for part in THIRDS.values() for i in part) == list(range(LAYERS))
    assert sorted(i for part in FINER.values() for i in part) == list(THIRDS["skipmid"])
