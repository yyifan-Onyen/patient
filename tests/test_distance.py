from analysis.distance import divergence, table


def test_the_divergence_compares_a_reply_at_its_own_prompt():
    replies = [dict(manner="direct", side="a"), dict(manner="reserved", side="b")]
    mine = [{"direct|a": -10.0, "reserved|a": -99.0}, {"reserved|b": -20.0}]
    other = [{"direct|a": -13.0, "reserved|a": -1.0}, {"reserved|b": -21.0}]
    assert divergence(replies, mine, other) == 2.0 and divergence(replies, mine, mine) == 0


def test_a_kind_without_a_scored_run_is_left_out():
    row = dict(DA=77.94, out=5.2, back=4.8, bits=1.331, slope=104.6, manner=42.0)
    lines = table({"KL": [row, row], "Later": []})
    assert r"KL & 2 & $77.9$ & $5$ & $5$ & $1.33$ & $105$ & $42.0$ \\" in lines
    assert not any("Later" in s for s in lines)
