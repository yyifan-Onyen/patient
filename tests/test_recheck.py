import json
from types import SimpleNamespace

import pytest

from analysis import recheck


def test_questions_match_the_main_reading_and_ask_for_an_explanation(tmp_path, monkeypatch):
    from patientrsi import traits

    cards, items = recheck.design("dev", "core")
    items = items[:2]
    draws = [
        dict(item_id=it["item_id"], side=side, k=k, text=f"reply {k}", finish="stop")
        for it in items
        for side in ("a", "b")
        for k in range(recheck.K)
    ]
    monkeypatch.setattr(recheck, "design", lambda split, part: (cards, items))
    monkeypatch.setattr(recheck, "folder", lambda run, split, name: tmp_path)
    (tmp_path / "sample-0000.json").write_text(json.dumps(dict(result=dict(replies=draws))))
    asked = []

    def answer(workers, role, rows, choices):
        asked.extend(r["messages"][1]["content"] for r in rows)
        return ["A"] * len(rows)

    monkeypatch.setattr(recheck, "explained", answer)
    recheck.read(SimpleNamespace(), "run", "dev", "x")
    rows = recheck.questions(draws, cards, items)
    assert len(rows) == 4 and len(asked) == 8
    card, it = cards[items[0]["patient_id"]], items[0]
    text = next(d["text"] for i, d in enumerate(draws) if i == sorted(recheck.audit_indices(draws))[0])
    key = f"{it['item_id']}:a"
    assert rows[0]["manner"] == traits.manner(card, it[recheck.sampling.SIDES["a"]], text, key)
    assert rows[0]["case"] == traits.case(card, cards, text, key)
    assert all(q.endswith("'Answer: A' or 'Answer: B' or 'Answer: C' or 'Answer: D'.") for q in asked)
    out = json.loads((tmp_path / "traits-O20.json").read_text())["result"]
    assert [r["manner"] for r in out] == [r["manner"][1] == "A" for r in rows]


def test_table_keeps_missing_readings_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(recheck, "folder", lambda run, split, name: tmp_path / run / name)
    done = tmp_path / "cross-8b/vanilla-20261207"
    done.mkdir(parents=True)
    (done / "traits-O20-summary.json").write_text(json.dumps(dict(manner=0.412, case=0.8, n=1)))
    text = recheck.fill(recheck.TABLE.read_text())
    assert r"Vanilla GRPO, 8B & \pending & \pending & 41.2 & 80.0 \\" in text
    assert text.count(r"\pending &") + text.count(r"\pending \\") == 14
    with pytest.raises(ValueError):
        recheck.fill("no rows")
