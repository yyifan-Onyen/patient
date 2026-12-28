import json

from analysis import recheck, voices
from patientrsi import traits


def test_voices_asks_the_main_question_and_keeps_the_choice(tmp_path, monkeypatch):
    cards, items = recheck.design("dev", "core")
    items = items[:3]
    draws = [
        dict(item_id=it["item_id"], side=side, k=k, text=f"reply number {k}", finish="stop")
        for it in items
        for side in ("a", "b")
        for k in range(voices.K)
    ]
    (tmp_path / "sample-0000.json").write_text(json.dumps(dict(result=dict(replies=draws))))
    monkeypatch.setattr(voices, "design", lambda split, part: (cards, items))
    monkeypatch.setattr(voices, "folder", lambda run, split, name: tmp_path)
    asked = {}

    def answer(reader, workers, questions):
        asked[len(asked)] = questions
        return ["B"] * len(questions)

    monkeypatch.setattr(voices, "heard", answer)
    main = recheck.questions(draws, cards, items)
    plain = voices.read("J14", None, "run", "dev", "x", "plain")
    assert asked[0] == [r["manner"][0] for r in main]  # word for word the main reading
    assert [r["heard"] == r["style"] for r in plain] == [r["manner"][1] == "B" for r in main]
    voices.read("J14", None, "run", "dev", "x", "reworded")
    given = [w for s in traits.STYLES.values() for w in ("eager", "apologizes", "annoyed", "hesitant") if w in s]
    assert len(given) == 4 and not any(w in q for q in asked[1] for w in given)
    table = voices.confusion(plain)
    assert table and all(abs(sum(row.values()) - 100) < 1e-6 for row in table.values())


def test_confusion_counts_what_was_heard():
    rows = [dict(style=s, heard="direct") for s in traits.STYLES] + [dict(style="pleasing", heard="pleasing")]
    assert voices.confusion(rows)["pleasing"] == dict(direct=50.0, reserved=0.0, irritable=0.0, pleasing=50.0)
    assert voices.recognized(rows)["irritable"] == 0
