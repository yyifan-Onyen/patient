"""The second reading keeps the order of the replies across shards and averages contrasts per patient."""

import json

import pytest

from analysis import second_reaction as m


@pytest.fixture
def stored(monkeypatch, tmp_path):
    _cards, bank = m.design("dev", "core")
    replies = [
        dict(item_id=it["item_id"], side=s, k=k, text=f"{it['item_id']} {s} {k}", finish="stop")
        for it in bank
        for s in ("a", "b")
        for k in range(m.K)
    ]
    (tmp_path / "sample-0000.json").write_text(json.dumps(dict(result=dict(replies=replies))))
    monkeypatch.setattr(m, "folder", lambda *a: tmp_path)
    seen = []
    monkeypatch.setattr(m, "annotate", lambda cards, items, part, **k: seen.append((items, part)) or {})
    ps = lambda it: 1.0 if it["family"] in ("R1", "R4", "R5") else 0.0  # noqa: E731
    monkeypatch.setattr(
        m.sampling,
        "records",
        lambda items, *a: [dict(patient_id=i["patient_id"], family=i["family"], ps=ps(i)) for i in items],
    )
    return bank, seen, tmp_path


def test_shards_hold_their_own_replies_and_controls_do_not_count(stored):
    bank, seen, folder = stored
    out = m.read(None, "acl21", "base")
    assert sum(len(items) for items, _ in seen) == len(bank)
    for items, part in seen:
        assert [r["item_id"] for r in part] == [it["item_id"] for it in items for _ in range(2 * m.K)]
    assert out["DA"] == 0.5 and len(out["per_patient"]) == 60
    m.read(None, "acl21", "base")
    assert len(seen) == len(list((folder / "reactions-O20").iterdir()))  # the second call reads the store


def test_missing_replies_are_refused(stored):
    _, _, folder = stored
    data = json.loads((folder / "sample-0000.json").read_text())
    data["result"]["replies"].pop()
    (folder / "sample-0000.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incomplete"):
        m.read(None, "acl21", "base")
