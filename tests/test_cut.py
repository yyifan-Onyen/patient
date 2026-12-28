import json

from analysis import cut
from patientrsi import traits


def test_both_sides_are_cut_to_the_shorter_reply_and_get_the_main_questions():
    cards, items = cut.design("dev", "core")
    items = items[:2]
    keys = [(it["item_id"], s) for it in items for s in ("a", "b")]
    base = {k: "one two three four five" for k in keys}
    trained = {k: "yes sure" if i % 2 else "a b c d e f g" for i, k in enumerate(keys)}
    out = cut.rows(cards, items, base, trained)
    pairs = list(zip(out[::2], out[1::2], strict=True))
    assert all(a["policy"] == "reference" and b["policy"] == "trained" and a["words"] == b["words"] for a, b in pairs)
    assert [a["words"] for a, _ in pairs] == [5, 2, 5, 2]
    assert [(a["whole"], b["whole"]) for a, b in pairs[:2]] == [(True, False), (False, True)]
    card, key = cards[items[0]["patient_id"]], f"{items[0]['item_id']}:b"
    main = traits.manner(card, items[0][cut.sampling.SIDES["b"]], "one two", key)
    row = pairs[1][0]
    assert row["manner"] == main[0] and row["options"][traits.LETTERS.index(main[1])] == card["style"]
    assert row["case"] == traits.case(card, cards, "one two", key)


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
    assert len(out) == 8 and all(r["words"] == 3 and r["whole"] == (r["policy"] == "trained") for r in out)
    assert all(r["heard"] == r["options"][0] and r["manner"] == (r["heard"] == r["style"]) for r in out)
    assert (tmp_path / "vanilla" / "cut-J14.json").exists()
