import json
from types import SimpleNamespace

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
    monkeypatch.setattr(recheck, "folder", lambda run, split, name: tmp_path / split / run / name)
    done = tmp_path / "test/acl21/vanilla-20261207"
    done.mkdir(parents=True)
    (done / "traits-O20-summary.json").write_text(json.dumps(dict(manner=0.9, case=0.8, n=1)))
    picked = [dict(style="direct", heard="direct")] * 2 + [dict(style="direct", heard="pleasing")] * 3
    (done / "voices-O20-plain.json").write_text(json.dumps(dict(result=picked)))
    text = recheck.table()
    row = r"\quad Vanilla GRPO, seed 1 & \pending & \pending & $40.0$ & $80.0$ \\"
    # Manner comes from the pass that stored the pick. The same policy on the development cases stays pending.
    assert text.count(row) == 1 and text.index(row) < text.index("60 development cases")
    pending = text.count(r"\pending &") + text.count(r"\pending \\")
    assert pending == 4 * len(recheck.ROWS) - 2 and "marks readings we do not have" in text
