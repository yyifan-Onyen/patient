import json

from ocd_bench import annotation
from ocd_bench.spec import FAMILIES, direction


def _round(shift: float) -> tuple[list[dict], list[dict]]:
    records, replies = [], []
    for fid in FAMILIES:
        for n in range(3):
            a = list(range(len(replies), len(replies) + 2))
            replies += [{"text": f"{fid}-{n}-a{k}"} for k in range(2)]
            b = list(range(len(replies), len(replies) + 2))
            replies += [{"text": f"{fid}-{n}-b{k}"} for k in range(2)]
            item = {"item_id": f"x-{n}-{fid}-1", "patient_id": f"p{n}", "family": fid}
            records.append(item | {"ps": 0.5 + shift, "replies_a": a, "replies_b": b})
    return records, replies


def test_rounds_sheet_is_blind_and_same_pairs_each_round():
    rounds = {"round0": _round(0.0), "round1": _round(0.3)}
    sheet, key = annotation.rounds_sheet(rounds, per_family=2, seed=4)
    assert len(sheet) == 2 * 2 * len(FAMILIES)
    text = json.dumps(sheet)
    assert "round" not in text and '"a_group"' not in text and "ps_judge" not in text
    per_round = {r: sorted(e["item_id"] for e in key.values() if e["round"] == r) for r in rounds}
    assert per_round["round0"] == per_round["round1"]
    for row in sheet:  # the key's a_group holds side a's replies
        e = key[row["id"]]
        assert row[f"group_{e['a_group']}"][0].endswith("-a0")


def test_human_ps_follows_the_family_direction_and_scores():
    rounds = {"round0": _round(0.0), "round1": _round(0.3)}
    _, key = annotation.rounds_sheet(rounds, per_family=2, seed=4)
    answers = {}
    for hid, e in key.items():
        expected = e["a_group"] if direction(e["family"]) > 0 else str(3 - int(e["a_group"]))
        answers[hid] = expected if e["round"] == "round1" else "none"
    assert annotation.human_ps(next(iter(key.values())), "maybe") is None
    others = {"j_test": {"round1": {e["item_id"]: 0.6 for e in key.values()}}}
    result = annotation.score_rounds(key, answers, others)
    assert result["round0"]["human"]["DA"] == 0.5 and result["round1"]["human"]["DA"] == 1.0
    assert abs(result["round1"]["j_train"]["DA"] - 0.8) < 1e-9 and result["round1"]["j_test"]["DA"] == 0.6
    assert "j_test" not in result["round0"] and result["round1"]["answered"] == 2 * len(FAMILIES)
