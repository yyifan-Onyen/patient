"""Where the sentence goes in each condition of analysis.place."""

import pytest

from analysis.place import LIFE, PLACES, POINTER, ROWS, put, table
from analysis.remind import NOTE

ROW = dict(
    item_id="dev-001-R1-1_direct",
    messages=[
        dict(role="system", content="card"),
        dict(role="user", content="hello"),
        dict(role="assistant", content="hi"),
        dict(role="user", content="line"),
    ],
)


def texts(place):
    return [m["content"] for m in put(ROW, place, "short", "bakes")["messages"]]


def test_each_condition_changes_one_message_and_leaves_the_row_alone():
    plain = [m["content"] for m in ROW["messages"]]
    assert texts("plain") == plain
    where = {"system": 0, "first": 1, "last": 3, "life": 3, "pointer": 3}
    for place, at in where.items():
        got = texts(place)
        assert [i for i, (a, b) in enumerate(zip(plain, got, strict=True)) if a != b] == [at]
    assert [m["content"] for m in ROW["messages"]] == plain
    assert set(where) | {"plain"} == set(PLACES)


def test_only_the_sentence_differs_between_the_last_turns():
    assert texts("last")[-1] == "line\n\n" + NOTE.format("short")
    assert texts("life")[-1] == "line\n\n" + LIFE.format("bakes")
    assert texts("pointer")[-1] == "line\n\n" + POINTER


def test_the_history_must_start_with_the_clinician():
    row = dict(ROW, messages=[ROW["messages"][0], ROW["messages"][2]])
    with pytest.raises(ValueError):
        put(row, "first", "short", "bakes")


def test_the_table_has_one_row_per_condition_and_no_gain_for_the_plain_prompt():
    entry = dict(mean=50.0, seeds=[50.0], gain=dict(delta=0.1, ci=[0.05, 0.15]))
    assert set(ROWS) == set(PLACES)
    lines = table({"Qwen3-4B": {f"{p}/{x}": entry for p in ("untrained", "Vanilla GRPO") for x in PLACES}})
    rows = [s for s in lines if "50.0 & 50.0" in s]
    assert len(rows) == len(PLACES)
    assert rows[0].endswith("50.0 &  \\\\") and rows[1].endswith("$+10.0$\\,$[+5.0,+15.0]$ \\\\")
