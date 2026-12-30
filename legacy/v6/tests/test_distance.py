from math import log

from analysis.distance import apart, divergence, listen, table


def test_the_divergence_compares_a_reply_at_its_own_prompt():
    replies = [dict(manner="direct", side="a"), dict(manner="reserved", side="b")]
    mine = [{"direct|a": -10.0, "reserved|a": -99.0}, {"reserved|b": -20.0}]
    other = [{"direct|a": -13.0, "reserved|a": -1.0}, {"reserved|b": -21.0}]
    assert divergence(replies, mine, other) == 2.0 and divergence(replies, mine, mine) == 0


def test_a_kind_without_a_scored_run_is_left_out():
    row = dict(DA=77.94, out=5.2, back=4.8, bits=1.331, slope=104.6, heard=71.2, manner=42.0)
    lines = table({"KL": [row, row], "Later": []})
    assert r"KL & 2 & $77.9$ & $5$ & $5$ & $1.33$ & $105$ & $71$ & $42.0$ \\" in lines
    assert not any("Later" in s for s in lines)


def test_a_listener_is_unsure_of_neutral_replies_and_sure_but_wrong_if_all_manners_share_one_voice():
    replies = [dict(manner=m, side="a") for m in ("direct", "reserved")]
    neutral = listen(replies, [{"direct|a": -5.0, "reserved|a": -5.0}] * 2)
    assert neutral["sure"] == 50
    shared = listen(replies, [{"direct|a": -5.0, "reserved|a": -5.0 - log(9)}] * 2)
    assert round(shared["sure"]) == 90 and shared["heard"] == 50 and shared["picks"] == dict(direct=1, reserved=0)


def test_listeners_agree_if_all_manners_shift_alike():
    replies = [dict(manner="direct", side="a"), dict(manner="reserved", side="a")]
    before = [{"direct|a": -3.0, "reserved|a": -5.0}, {"direct|a": -9.0, "reserved|a": -4.0}]
    shifted = [{k: v + 7 for k, v in s.items()} for s in before]
    merged = [{k: -2.0 for k in s} for s in before]
    assert abs(apart(replies, shifted, before)) < 1e-12
    assert apart(replies, merged, before) > 0.3
