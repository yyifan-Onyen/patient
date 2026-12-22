import json

import pytest

from ocd_bench import annotation
from ocd_bench.schema import assemble


def test_kappa():
    assert annotation.cohen_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    assert annotation.cohen_kappa(["A", "B", "A", "B"], ["B", "A", "B", "A"]) == -1.0
    assert annotation.cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == pytest.approx(0.0)


def test_sheets_hide_poles_and_key_follows_direction(bundle):
    _, items = assemble(bundle, "dev")
    chosen = annotation.sample_pairs(items, per_family=20, seed=1)
    identify, direction_rows, key = annotation.h_rule_sheets(chosen, seed=1)
    assert len(identify) == 12 and len(direction_rows) == 6
    text = json.dumps(identify + direction_rows)
    assert '"good"' not in text and '"bad"' not in text and "pole" not in json.dumps(direction_rows)
    # ids are anonymous: no item id or side on the identify sheet
    assert all(row["id"].startswith("L") and "-R" not in row["id"] for row in identify)
    # perfect answers pass every family
    answers_i = {rid: entry["pole"] for rid, entry in key["identify"].items()}
    answers_d = {iid: {"direction": str(more), "minimal": "YES"} for iid, more in key["direction"].items()}
    result = annotation.score_h_rule(key, answers_i, answers_d)
    assert all(r["passed"] and r["minimal_passed"] for r in result.values())
    # R7 and R8 expect the bad line (direction -1): the key names the position of line_b
    for row in direction_rows:
        fam = row["family"]
        item = next(it for it in items if it["item_id"] == row["id"])
        expected_line = item["line_a"] if fam not in ("R7", "R8") else item["line_b"]
        assert row[f"line_{key['direction'][row['id']]}"] == expected_line


def test_core_check_key_matches_metric_side():
    recs = []
    for fam, ps in (("R1", 0.9), ("R7", 0.9), ("R4", 0.5)):
        recs.append({"item_id": f"dev-001-{fam}-1", "family": fam, "ps": ps, "replies_a": [0], "replies_b": [1]})
    replies = [{"text": "side a"}, {"text": "side b"}]
    sheet, key = annotation.core_check_sheet(recs, replies, per_family=5, eta=0.1, seed=3)
    rows = {r["id"]: r for r in sheet}
    assert key["dev-001-R4-1"] == "none"
    # R1 (+1): PS 0.9 means side a has more facts; R7 (-1): PS 0.9 means side b asks for explanations more
    assert rows["dev-001-R1-1"][f"group_{key['dev-001-R1-1']}"] == ["side a"]
    assert rows["dev-001-R7-1"][f"group_{key['dev-001-R7-1']}"] == ["side b"]
    perfect = annotation.score_core_check(key, dict(key))
    assert perfect["R1"]["agreement"] == 1.0
