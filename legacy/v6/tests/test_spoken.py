"""The copy keeps every field of a reply but the text, and the source stays as it was."""

import json

import pytest

from analysis import spoken as module


@pytest.fixture
def runs(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "CONFIG", {"run": "x-spoken"})
    monkeypatch.setattr(module.traits, "folder", lambda run, split, name: tmp_path / run / split / name)
    d = tmp_path / "x/dev/sum-1"
    d.mkdir(parents=True)
    reply = dict(item_id="i", side="a", k=0, seed=3, text="(Sighs.) Yes.", finish="stop", tokens=5, prompt_tokens=9)
    (d / "sample-0000.json").write_text(json.dumps(dict(input_hash="h", result=dict(replies=[reply], duration=2.0))))
    return tmp_path, reply


def test_only_the_text_changes(runs):
    root, reply = runs
    before = (root / "x/dev/sum-1/sample-0000.json").read_text()
    assert module.store("x/sum-1", "dev") == "sum-1"
    made = json.loads((root / "x-spoken/dev/sum-1/sample-0000.json").read_text())
    assert made["result"]["replies"] == [reply | {"text": "Yes."}]
    assert (root / "x/dev/sum-1/sample-0000.json").read_text() == before


def test_a_policy_is_identified_by_its_replies(runs):
    root, reply = runs
    module.store("x/sum-1", "dev")
    first = module.policy("dev", "sum-1")
    f = root / "x/dev/sum-1/sample-0000.json"
    f.write_text(json.dumps(dict(input_hash="h", result=dict(replies=[reply | {"text": "No."}], duration=2.0))))
    module.store("x/sum-1", "dev")
    assert module.policy("dev", "sum-1") != first


def test_a_missing_policy_is_refused(runs):
    with pytest.raises(FileNotFoundError):
        module.store("x/other", "dev")
