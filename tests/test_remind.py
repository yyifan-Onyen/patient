import pytest
import torch
from safetensors.torch import load_file, save_file

from analysis import remind as module
from analysis.remind import described, remind
from ocd_bench.spec import template


def test_only_the_last_clinician_turn_changes_and_names_the_own_manner():
    styles = template()["styles"]
    cards = {f"p-{s}": dict(style=s) for s in styles}
    items = [dict(item_id=f"i-{s}", patient_id=f"p-{s}") for s in styles]
    rows = [
        dict(item_id=f"i-{s}", messages=[dict(role="system", content="card"), dict(role="user", content="How so?")])
        for s in styles
    ]
    got = remind(rows, described(cards, items))
    for r, s, old in zip(got, styles, rows, strict=True):
        assert r["messages"][0] == old["messages"][0]
        assert r["messages"][1]["content"] == f"How so?\n\n(Stay in your conversation style: {styles[s]})"
        assert old["messages"][1]["content"] == "How so?"
    with pytest.raises(ValueError):
        remind([dict(rows[0], messages=[dict(role="assistant", content="Hi")])], described(cards, items))


@pytest.mark.parametrize("kind, source", [("remind", "acl21/vanilla"), ("remindsum", "cross-4b/sum50_75")])
def test_the_sentence_is_added_to_a_copy_of_the_trained_policy(monkeypatch, tmp_path, kind, source):
    made = tmp_path / f"{source}-1" / f"checkpoint-{module.STEPS}"
    made.mkdir(parents=True)
    save_file({"w": torch.ones(2)}, made / "adapter_model.safetensors")
    for f in ("adapter_config.json", "trainer_state.json"):
        (made / f).write_text(source)
    monkeypatch.setattr(module, "CKPT", tmp_path / "cross-4b")
    monkeypatch.setattr(module, "ROOT", tmp_path / "runs")
    monkeypatch.setitem(module.CONFIG, "run", "cross-4b")
    module.make(f"{kind}-1")
    copy = tmp_path / "cross-4b" / f"{kind}-1" / f"checkpoint-{module.STEPS}"
    assert (copy / "adapter_config.json").read_text() == source
    assert load_file(copy / "adapter_model.safetensors")["w"].tolist() == [1, 1]
