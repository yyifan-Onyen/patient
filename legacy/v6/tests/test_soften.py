import json

import pytest

from analysis.soften import soften


def test_only_the_scale_changes_and_the_source_stays(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = dict(lora_alpha=32, r=16, alpha_pattern={}, rank_pattern={}, use_dora=False)
    (source / "adapter_config.json").write_text(json.dumps(config))
    (source / "adapter_model.safetensors").write_bytes(b"weights")
    (source / "trainer_state.json").write_text("{}")
    dest = soften(source, tmp_path / "dest", 0.5)
    assert json.loads((dest / "adapter_config.json").read_text()) == config | dict(lora_alpha=16)
    assert (dest / "adapter_model.safetensors").read_bytes() == b"weights"
    assert json.loads((source / "adapter_config.json").read_text()) == config
    (dest / "adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError):
        soften(source, dest, 0.5)
