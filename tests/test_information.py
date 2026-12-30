from math import log

import pytest

from analysis.information import KINDS, measures, prompts


@pytest.mark.parametrize("kind", KINDS)
def test_prompts_of_one_turn_differ_only_in_the_manner(kind):
    rows = prompts(kind)
    first = [r for r in rows if r["item"] == rows[0]["item"] and r["side"] == "a"]
    bare = set()
    for r in first:
        text = r["messages"][0]["content"]
        assert text.count(KINDS[kind][r["manner"]]) == 1
        bare.add(text.replace(KINDS[kind][r["manner"]], ""))
    assert len(first) == 4 and len(bare) == 1


def test_information_reaches_its_bounds():
    same, never = log(0.5), -1000.0

    def reply(scores):
        return dict(patient="p", manner="m", side="a", scores=scores)

    telling = reply({"m|a": same, "n|a": never, "o|a": never, "p|a": never, "m|b": never})
    silent = reply({"m|a": same, "n|a": same, "o|a": same, "p|a": same, "m|b": same})
    assert measures([telling], list("mnop"))["p"] == pytest.approx(dict(manner=2, turn=1, observer=1))
    assert measures([silent], list("mnop"))["p"] == pytest.approx(dict(manner=0, turn=0, observer=0.25))
