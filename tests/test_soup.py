import pytest
import torch

from analysis.soup import add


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
