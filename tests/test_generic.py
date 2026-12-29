"""The generic reward sees no target reaction, breaks ties and keeps the case check."""

import pytest

from analysis import generic
from patientrsi import examples, online


class Reader:
    def __init__(self, probs):
        self.probs, self.rows = probs, []

    def generate(self, role, model, rows, params, probs):
        self.rows += rows
        assert role == "judge" and probs == examples.RATING
        return [dict(probs=self.probs(r["messages"][1]["content"])) for r in rows]


ITEM = dict(item_id="i", patient_id="p", prefix=[], line_a="Hello?", line_b="Go on.")


def reply(text, side="a", finish="stop"):
    return dict(item_id="i", side=side, text=text, finish=finish)


def test_expected_rating_separates_replies_with_the_same_best_digit():
    low, high = ({"1": 0, "2": 0, "3": x, "4": 1 - x, "5": 0} for x in (0.4, 0.1))
    assert generic.expected(low) < generic.expected(high) < 0.8
    assert generic.expected({"5": 1.0}) == 1


def test_rubric_averages_its_questions_and_skips_invalid_replies(monkeypatch):
    monkeypatch.setattr(generic, "card_block", lambda card: "CARD")
    reader = Reader(lambda q: {"5": 1.0} if "way of speaking" in q else {"1": 1.0})
    replies = [reply("Yes."), reply("Yes."), reply("cut", finish="length"), reply("Yes.", side="b")]
    scores = generic.rate("rubric", reader, {"i": ITEM}, {"p": {}}, replies)
    assert scores == pytest.approx([0.4, 0.4, 0.0, 0.4])
    assert len(reader.rows) == 2 * len(generic.RUBRIC)  # equal questions are asked once, per clinician line


def test_no_question_names_a_target_reaction():
    text = " ".join(generic.wording("generic") + generic.wording("rubric")).lower()
    for word in ("disclos", "withhold", "judgment", "open question", "clarif", "correct", "change talk", "emotion"):
        assert word not in text


def test_credit_keeps_the_case_check_and_groups_by_line(monkeypatch):
    r = dict(replies_a=[1, 0], replies_b=[2, 3], faithful=[True, False, True, True])
    assert generic.credit("absolute", ITEM, r, None, quality=[0.9, 0.5, 0.7, 0.0]) == [0.5, 0.0, 0.7, 0.0]
    for owner, name in ((online, "SINGLE"), (online, "credit"), (examples, "ratings")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    assert online.prompt_order([ITEM], "absolute") == (["i"], 2 * online.K)
    generic.install("generic")
    assert online.prompt_order([ITEM], "absolute") == (["i/a", "i/b"], online.K)
    assert online.credit is generic.credit
