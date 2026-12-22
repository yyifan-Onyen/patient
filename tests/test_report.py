import json

from ocd_bench import report
from ocd_bench.schema import assemble


def fake_arms(items):
    arms, judge = {}, {}
    for arm in ("x", "y"):
        replies, answers = [], {}
        for it in items:
            for side in ("a", "b"):
                for k in range(3):
                    replies.append(
                        {"item_id": it["item_id"], "side": side, "k": k, "text": f"{arm} {side} {k}", "finish": "stop"}
                    )
                    good = (side == "a") == (k < 2 if arm == "x" else k < 1)
                    label = {
                        "R6": {"talk": "CHANGE" if good else "SUSTAIN"},
                        "R7": {"clarify": "YES" if good else "NO"},
                    }
                    answers[len(replies) - 1] = label.get(it["base_family"], {}) | {"fidelity": "OK"}
        if arm == "x":
            replies[0]["finish"] = "length"  # an invalid reply: never shown, metric 0, unfaithful
        arms[arm], judge[arm] = replies, answers
    return arms, judge


def test_sheets_are_blind_and_human_labels_reproduce_the_judge(bundle):
    card, item_list = assemble(bundle, "dev")
    items = {it["item_id"]: it for it in item_list}
    cards = {bundle["patient_id"]: card}
    arms, judge = fake_arms(item_list)
    sheet, key = report.reading_sheet(arms, items, cards, ["R6", "R7"], 2, seed=0)
    assert '"x"' not in json.dumps(sheet) and "arm" not in json.dumps(sheet)
    assert len(sheet) == sum(it["family"] in ("R6", "R7") for it in item_list)
    assert all(len(g["lines"]) == 2 for g in sheet)
    answers = {rid: judge[e["arm"]][e["reply"]][e["kind"]] for rid, e in key.items()}
    records = report.reading_records(key, answers, arms, items, cards, judge)
    out = report.summary(records, {}, rounds=50, seed=0)
    for arm in arms:
        assert out[arm]["human"]["PS_R6"]["value"] == out[arm]["j_test"]["PS_R6"]["value"]
        assert out[arm]["human"]["PS_R7"]["value"] == out[arm]["j_test"]["PS_R7"]["value"]
    fid_sheet, fid_key = report.fidelity_sheet(arms, items, cards, per_arm=len(arms["x"]), seed=0)
    assert sum(len(line["replies"]) for g in fid_sheet for line in g["lines"]) == len(fid_key) - 1
    shown = {rid for rid, e in fid_key.items() if e["shown"]}
    assert len(fid_key) == 2 * len(arms["x"]) and len(shown) == len(fid_key) - 1  # arm x's invalid reply is hidden
    flags = report.fidelity_flags(fid_key, {rid: "OK" for rid in shown}, arms, items, judge)
    out = report.summary({}, flags, rounds=50, seed=0)
    assert out["x"]["human"]["F"]["value"] == out["x"]["j_test"]["F"]["value"] == 1 / len(arms["x"])
    assert out["y"]["human"]["F"]["value"] == 0.0


def test_a_patient_draw_keeps_the_same_patients_for_every_family(bundle):
    card, item_list = assemble(bundle, "dev")
    twin = [it | {"item_id": it["item_id"] + "-twin", "patient_id": "twin"} for it in item_list]
    items = {it["item_id"]: it for it in item_list + twin}
    cards = {bundle["patient_id"]: card, "twin": card}
    arms, _ = fake_arms(item_list + twin)
    full, _ = report.reading_sheet(arms, items, cards, ["R6", "R7"], 2, seed=0)
    drawn, key = report.reading_sheet(arms, items, cards, ["R6", "R7"], 2, seed=0, patients=1)
    assert len(drawn) == len(full) // 2
    assert len({items[e["item_id"]]["patient_id"] for e in key.values()}) == 1
