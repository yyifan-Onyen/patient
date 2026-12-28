import json

from analysis import cut
from patientrsi import traits


def test_cut_replies_have_the_trained_length_and_the_main_questions(tmp_path, monkeypatch):
    cards, items = cut.design("dev", "core")
    items = items[:2]
    keys = [(it["item_id"], s) for it in items for s in ("a", "b")]
    base = {k: "one two three four five" for k in keys}
    trained = {k: "yes sure" if i % 2 else "a b c d e f g" for i, k in enumerate(keys)}
    out = cut.rows(cards, items, base, trained)
    assert [r["words"] for r in out] == [5, 2, 5, 2] and [r["whole"] for r in out] == [True, False, True, False]
    card, key = cards[items[0]["patient_id"]], f"{items[0]['item_id']}:b"
    assert out[1]["manner"] == traits.manner(card, items[0][cut.sampling.SIDES["b"]], "one two", key)
    assert out[1]["case"] == traits.case(card, cards, "one two", key)


def test_read_uses_the_stored_audited_replies(tmp_path, monkeypatch):
    cards, items = cut.design("dev", "core")
    items = items[:2]
    for name, words in (("base", 9), ("vanilla", 3)):
        (tmp_path / name).mkdir()
        draws = [
            dict(item_id=it["item_id"], side=s, k=k, text=" ".join(["word"] * words), finish="stop")
            for it in items
            for s in ("a", "b")
            for k in range(cut.K)
        ]
        (tmp_path / name / "sample-0000.json").write_text(json.dumps(dict(result=dict(replies=draws))))
    monkeypatch.setattr(cut, "design", lambda split, part: (cards, items))
    monkeypatch.setattr(cut, "folder", lambda run, split, name: tmp_path / name)
    monkeypatch.setattr(cut, "ask", lambda workers, questions, choices: ["A"] * len(questions))
    out = cut.read(None, "run/base", "run/vanilla", "test")
    assert len(out) == 4 and all(r["words"] == r["target"] == 3 and not r["whole"] for r in out)
    assert (tmp_path / "vanilla" / "cut-J14.json").exists()
