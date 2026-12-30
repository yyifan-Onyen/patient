import pytest

from ocd_bench.prompts import patient_messages
from patientrsi import evaluate, speaker
from patientrsi.protocol import RUN, K


def test_policies_of_other_runs_keep_their_folder():
    assert evaluate.locate("merged-1") == (RUN, "merged-1")
    assert evaluate.locate("acl21/base") == ("acl21", "base")
    assert evaluate.adapter("acl21/base") is None
    with pytest.raises(FileNotFoundError):
        evaluate.adapter("reaction-1")


def test_one_audited_draw_per_line():
    replies = [dict(item_id=i, side=s, k=k) for i in ("x", "y") for s in "ab" for k in range(K)]
    assert [i // K for i in evaluate.audited(replies)] == [0, 1, 2, 3]


def test_shuffled_options_keep_track_of_the_truth():
    for key in map(str, range(20)):
        options, gold = evaluate.shuffled(["true", "x", "y", "z"], key)
        assert options[evaluate.LETTERS.index(gold)] == "true"


def test_the_note_repeats_the_manner_after_the_clinician_line():
    plain, noted = (evaluate.prompts("dev", p, evaluate.SEEDS[0]) for p in ("base", "remind-1"))
    style = {it["item_id"]: evaluate.design("dev")[0][it["patient_id"]]["style"] for it in evaluate.design("dev")[1]}
    for a, b in zip(plain[:: 40 * K], noted[:: 40 * K], strict=True):
        assert a["messages"][:-1] == b["messages"][:-1] and a["seed"] == b["seed"]
        note = evaluate.NOTE.format(evaluate.STYLES[style[a["item_id"]]])
        assert b["messages"][-1]["content"] == f"{a['messages'][-1]['content']}\n\n{note}"


def test_lineup_changes_one_thing_at_a_time():
    cards, items = evaluate.design("dev")
    card = cards[items[0]["patient_id"]]
    line = speaker.lineup(card, cards, seed=1)
    assert line[0] == card and len(line) == 7
    assert {c["style"] for c in line[:4]} == set(speaker.STYLES)
    assert all(c["patient_id"] == card["patient_id"] for c in line[:4])
    assert all(c["style"] == card["style"] and c["patient_id"] != card["patient_id"] for c in line[4:])
    prompts = {str(patient_messages(c, items[0]["prefix"], items[0]["line_a"], "standard")) for c in line}
    assert len(prompts) == 7


def test_the_posterior_prefers_the_likeliest_speaker():
    assert speaker.posterior([-1.0] * 7) == pytest.approx(1 / 7)
    assert speaker.posterior([-0.5] + [-1.0] * 6) > 1 / 7 > speaker.posterior([-1.5] + [-1.0] * 6)
