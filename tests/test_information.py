import json
from math import log

import pytest

from analysis import information
from analysis.information import ROWS, measures, needed, summary, table, within

MANNERS = ("w", "x", "y", "z")


def one(manner, side, table):
    return dict(context="dev-001-R1-1", manner=manner, side=side, tokens=[1, 2]), table


def scores(voice, line):
    """Log likelihoods of a reply by w to line a. ``voice``: others under line a, ``line``: w under line b."""
    return {"w|a": log(0.5), "x|a": voice, "y|a": voice, "z|a": voice, "w|b": line}


def test_a_reply_that_only_one_manner_can_give_carries_two_bits_and_one_that_all_give_carries_none():
    never, same = -1e9, log(0.5)
    r, s = one("w", "a", scores(never, same))
    others = [dict(r, manner=m) for m in MANNERS[1:]]
    fill = {f"{m}|{x}": log(0.5) for m in MANNERS for x in "ab"}
    first, *rest = measures([r, *others], [s, fill, fill, fill])
    assert first["voice"] == pytest.approx(2) and first["reaction"] == pytest.approx(0) and first["observer"] == 1
    assert first["entropy"] == pytest.approx(1)
    assert all(x["voice"] == pytest.approx(0) and x["observer"] == pytest.approx(0.25) for x in rest)
    first = measures([r, *others], [scores(same, never), fill, fill, fill])[0]
    assert first["voice"] == pytest.approx(0) and first["reaction"] == pytest.approx(1)


def test_each_prompt_scores_what_the_two_ratios_need():
    replies = [dict(manner=m, side=s) for m in MANNERS for s in "ab"]
    seen = {(m, s): needed(replies, m, s) for m in MANNERS for s in "ab"}
    assert all(len(x) == 5 for x in seen.values())
    for i, r in enumerate(replies):
        assert all(i in seen[m, r["side"]] for m in MANNERS) and all(i in seen[r["manner"], s] for s in "ab")


def test_cases_weigh_the_same():
    row = dict(voice=1.0, reaction=0.0, entropy=0.0, observer=1.0, tokens=3)
    got = summary([dict(row, case="a"), dict(row, case="a"), dict(row, case="b", voice=0.0)])
    assert got["voice"]["mean"] == 0.5


def test_the_table_shows_only_policies_whose_runs_are_all_scored():
    row = dict(case="a", voice=1.0, reaction=0.5, entropy=9.0, observer=0.5, tokens=3)
    full, low = (summary([dict(row, voice=v), dict(row, case="b", voice=v)]) for v in (1.0, 0.25))
    rows = ROWS["Qwen3-4B"]
    got = {f"{n.replace('/', '--')}-{k}": full for n in rows["Untrained"] for k in ("trained", "new", "note")}
    got |= {f"{n.replace('/', '--')}-{k}": low for n in rows["Vanilla GRPO"] for k in ("trained", "new")}
    got |= {f"{n.replace('/', '--')}-{k}": low for n in rows["DPO"][:2] for k in ("trained", "new")}
    text = "\n".join(table(got))
    assert "Untrained & 1.00 &  & 50 & 0.50 & 9.0 & 1.00 & 50 & 1.00 & 50" in text
    assert "Vanilla GRPO & 0.25 & $-0.75$ $[-0.75, -0.75]$ & 50 & 0.50 & 9.0 & 0.25 & 50 & -- & --" in text
    assert "DPO" not in text and "Qwen3-8B" not in text


def test_full_rewards_are_compared_with_the_other_replies_to_the_same_line():
    def reply(line, reward, voice):
        return dict(case="a", line=line, reward=reward, voice=voice, observer=0.5)

    # Line 1 is personal and hard, line 2 impersonal and easy. Inside each line the reward costs 0.1 bits.
    found = [reply(1, 1.0, 1.4), *[reply(1, 0.0, 1.5)] * 3, *[reply(2, 1.0, 0.2)] * 3, reply(2, 0.5, 0.3)]
    got = within(found)
    assert abs(got["voice"]["delta"] + 0.1) < 1e-9 and got["share"] == 0.5
    assert got["voice"]["full"] - got["voice"]["rest"] < -0.5


def test_the_signal_counts_groups_whose_replies_earned_different_rewards(monkeypatch, tmp_path):
    names = [("train-001-R1-1", "a"), ("train-001-R1-1", "b"), ("train-002-R1-1", "a")]
    draw = dict(replies=[dict(item_id=i, side=s) for i, s in names for _ in range(2)], reward=[1, 0.5, 1, 1.0, 0, 0.0])
    for n, seed in enumerate(information.SEEDS):
        folder = tmp_path / information.OLD / f"vanilla-{seed}" / "draws"
        folder.mkdir(parents=True)
        (folder / "000.json").write_text(json.dumps(draw if n else dict(result=draw)))
    monkeypatch.setattr(information, "RUNS", tmp_path)
    assert information.signal() == {("R1", "a"): 0.5, ("R1", "b"): 0}
