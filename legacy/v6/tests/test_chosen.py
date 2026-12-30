from analysis.chosen import full, order
from patientrsi.protocol import K


def test_only_faithful_replies_that_show_the_target_are_kept():
    item = dict(family="R4", base_family="R4", pole="good")
    replies = [dict(text=f"{s}{k}", side=s, finish="stop") for s in "ab" for k in range(K)]
    record = dict(
        m_a=[1] * 3 + [0] * (K - 3), m_b=[0] * K, faithful=[False] + [True] * (2 * K - 1),
        replies_a=list(range(K)), replies_b=list(range(K, 2 * K)),
    )  # fmt: skip
    kept = full(item, record, replies)
    assert kept["a"] == ["a1", "a2"]  # the first is unfaithful, the others miss the target
    assert kept["b"] == [f"b{k}" for k in range(K)]


def test_every_line_counts_once_per_epoch_whatever_its_number_of_replies():
    got = order([1, 5, 2], 7, seed=1)
    assert len(got) == 7 and sorted(i for i, _ in got[:3]) == [0, 1, 2] == sorted(i for i, _ in got[3:6])
    assert all(k < [1, 5, 2][i] for i, k in got) and got == order([1, 5, 2], 7, seed=1) != order([1, 5, 2], 7, seed=2)


def test_the_second_round_reads_what_the_first_policy_said(monkeypatch, tmp_path):
    from analysis import chosen
    from ocd_bench.store import write_json

    pair = dict(item_id="p-R4-1", patient_id="p", family="R4", base_family="R4", pole="good", prefix=[])
    pair |= dict(line_a="A?", line_b="B?")
    replies = [dict(text=f"{s}{k}", side=s, finish="stop") for s in "ab" for k in range(K)]
    record = dict(m_a=[1] + [0] * (K - 1), m_b=[1] * K, faithful=[True] * 2 * K)
    record |= dict(replies_a=list(range(K)), replies_b=list(range(K, 2 * K)))
    write_json(tmp_path / "sample-0000.json", dict(result=dict(replies=replies)))
    write_json(tmp_path / "checked-0000.json", dict(result=dict(records=[record])))
    asked = []
    monkeypatch.setattr(chosen, "schedule", lambda seed: asked.append(seed) or ({"p": {}}, [pair]))
    monkeypatch.setattr(chosen, "patient_messages", lambda card, prefix, line, style: [line])
    rows, lines = chosen.corpus(tmp_path, 7)
    assert asked == [7] and lines == 2
    assert [(r["side"], r["texts"], r["messages"]) for r in rows] == [("a", ["a0"], ["A?"])]  # no reply to b is right
