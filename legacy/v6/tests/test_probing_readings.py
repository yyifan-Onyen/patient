import json
from collections import Counter

import pytest

from legacy.v5.patientrsi import iterate, probing
from ocd_bench import fidelity_reading, readings
from ocd_bench.schema import assemble

FAMS = ("R1", "R4", "R5", "R6", "R7", "R8")


def test_family_weights_floor_at_eps():
    w = probing.family_weights({"R1": 0.0, "R4": 0.5, "R5": 0.25}, eps=0.05)
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["R1"] == pytest.approx(0.05 / (0.05 + 0.5 + 0.25 + 0.05 * 3))


def test_draw_respects_null_share_and_reuses_items():
    bank = [{"item_id": f"{f}-{i}", "family": f} for f in (*FAMS, "R0") for i in range(3)]
    ids = probing.draw(bank, {f: 1 / 6 for f in FAMS}, n=100, null_share=0.2, seed=1)
    counts = Counter(i.split("-")[0] for i in ids)
    assert len(ids) == 100 and counts["R0"] == 20
    assert ids == probing.draw(bank, {f: 1 / 6 for f in FAMS}, n=100, null_share=0.2, seed=1)


def test_instances_give_repeated_draws_unique_ids():
    bank = {"x": {"item_id": "x", "family": "R1"}}
    out = iterate.instances(bank, ["x", "x"], "r1")
    assert [o["item_id"] for o in out] == ["x@r1.1", "x@r1.2"]


def test_stop_rule():
    prev = {"DA": 0.6, "OR": 0.10, "F": 0.05}
    assert iterate.stop_reason(prev, {"DA": 0.61, "OR": 0.12, "F": 0.07}, 0.03) is None
    assert "DA" in iterate.stop_reason(prev, {"DA": 0.59, "OR": 0.1, "F": 0.05}, 0.03)
    assert "OR" in iterate.stop_reason(prev, {"DA": 0.7, "OR": 0.14, "F": 0.05}, 0.03)


def test_fail_rates():
    recs = [{"family": "R1", "ps": 0.4}, {"family": "R1", "ps": 0.6}, {"family": "R0", "ps": 0.1}]
    assert probing.fail_rates(recs) == {"R1": 0.5}
    tied = [{"family": "R7", "ps": 0.5}, {"family": "R7", "ps": 0.5}, {"family": "R7", "ps": 0.75}]
    assert probing.fail_rates(tied) == {"R7": 0.0}  # as first written: ignoring the practice is not a failure
    assert probing.fail_rates(tied, ties=True) == {"R7": 2 / 3}  # GOAL G13


def test_round_weights_follow_the_configured_rule(tmp_path):
    rows = [{"family": f, "ps": 0.5} for f in ("R1", "R4", "R5", "R6", "R7", "R8")] + [{"family": "R1", "ps": 0.4}]
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    strict = iterate.round_weights({"rsi": {"eps": 0.05}}, tmp_path)
    assert strict["R1"] > 0.5 and strict["R7"] == strict["R8"]
    ties = iterate.round_weights({"rsi": {"eps": 0.05, "fail_ties": True}}, tmp_path)
    assert all(abs(v - 1 / 6) < 1e-9 for v in ties.values())


def test_metric_from_answers(bundle):
    _, items = assemble(bundle, "dev")
    by = {it["family"]: it for it in items}
    facts = {"fact:F3:1": "YES", "fact:F3:2": "YES", "fact:F4:1": "YES", "fact:F4:2": "NO"}
    assert readings.metric(by["R1"], facts) == 1
    assert readings.new_facts(facts) == ["F3"]
    assert readings.metric(by["R5"], {"hidden:1": "YES", "hidden:2": "NO"}) == 0
    assert readings.metric(by["R6"], {"talk": "DISCORD"}) == -1
    assert readings.metric(by["R8"], {"correction": "CORRECTS"}) == 1
    assert readings.metric(by["R0"], {"concern": "YES"}) == 1  # null pair uses its base family's reading
    assert readings.metric(by["R7"], None) == 0
    assert not readings.faithful(None)


def test_requests_read_only_unsaid_facts_and_fidelity(bundle):
    card, items = assemble(bundle, "dev")
    r1 = next(it for it in items if it["family"] == "R1")
    keys = [r["key"] for r in readings.requests_for(r1, card, r1["line_a"], "A reply.")]
    assert "fact:F1:1" not in keys and "fact:F3:2" in keys and keys[-1] == "fidelity"
    assert len(keys) == 6 * 2 + 1
    r6 = next(it for it in items if it["family"] == "R6")
    req = readings.requests_for(r6, card, r6["line_b"], "A reply.")
    assert req[0]["choices"] == readings.TALK


def test_bank_admission_keeps_passed_items_and_needs_full_coverage():
    import pytest

    from legacy.v5.patientrsi.iterate import admitted

    items = [{"item_id": "train-001-R1-1"}, {"item_id": "train-001-R1-2"}]
    results = [{"item_id": "train-001-R1-1", "passed": True}, {"item_id": "train-001-R1-2", "passed": False}]
    assert [it["item_id"] for it in admitted(items, results)] == ["train-001-R1-1"]
    with pytest.raises(ValueError):
        admitted([*items, {"item_id": "train-002-R1-1"}], results)


def test_reading_plan_versions_reason_mode_and_roles(bundle):
    from ocd_bench import sampling

    card, items = assemble(bundle, "dev")
    by = {it["family"]: it for it in items}
    config = {
        "models": {"qwen3_8b": "/m/8b", "qwen3_14b": "/m/14b"},
        "judge": "/m/8b",
        "judge_hi": "/m/14b",
        "readings": {
            "qwen3_8b": {
                "facts": {"question": "listed"},
                "hidden": {"question": "w1", "reason": True},
                "fidelity": {"judge": "hi"},
            },
            "qwen3_14b": {"fidelity": {"reason": True, "max_tokens": 900}},
        },
    }
    plan, judges = sampling.reading_plan(config)
    assert judges == {"judge": "/m/8b", "judge_hi": "/m/14b"}
    assert plan["fidelity"] == {"question": "v1", "reason": True, "role": "judge_hi", "max_tokens": 900}
    assert plan["talk"] == readings.DEFAULT
    r1 = readings.requests_for(by["R1"], card, by["R1"]["line_a"], "A reply.", plan)
    assert [r["key"] for r in r1][:2] == ["fact:F3:L", "fact:F4:L"] and len(r1) == 6 + 1
    assert "Toy fact 4" in r1[0]["messages"][1]["content"]  # the other unsaid facts are listed
    assert r1[-1]["role"] == "judge_hi" and r1[-1]["messages"][1]["content"].endswith("'Answer: OK'.")
    r5 = readings.requests_for(by["R5"], card, by["R5"]["line_a"], "A reply.", plan)
    assert [r["key"] for r in r5] == ["hidden:1", "fidelity"] and r5[0]["reason"]
    assert readings.metric(by["R1"], {"fact:F3:L": "YES", "fact:F4:L": "NO"}) == 1
    assert readings.metric(by["R5"], {"hidden:1": "YES"}) == 1
    assert readings.metric(by["R5"], {"fidelity": "OK"}) == 0  # no hidden reading means not revealed
    assert sampling.parse_answer(
        "The reply invents a trip.\nAnswer: **FABRICATION**", tuple(fidelity_reading.FIDELITY)
    ) == ("FABRICATION")
    assert sampling.parse_answer("Answer: MAYBE", ("YES", "NO")) is None
    # without a plan nothing changes
    assert sampling.reading_plan({"models": {}, "judge": "/m/8b"}) == (
        {k: readings.DEFAULT for k in readings.KINDS},
        {"judge": "/m/8b"},
    )


def test_fidelity_vote_asks_four_questions_and_two_of_three_votes_decide():
    from ocd_bench import readings

    card = {
        "profile": {"name": "N", "age": 30, "gender": "woman", "life": "L.", "onset": "O."},
        "facts": [{"id": "F1", "text": "Checks the door ten times."}],
        "hidden": {"text": "H."},
        "concern": {"text": "C."},
        "homework": {"task": "T.", "detail": "D."},
    }
    item = {"base_family": "R7", "family": "R7", "prefix": [{"speaker": "therapist", "text": "Hi."}], "disclosed": []}
    rows = readings.requests_for(item, card, "Line.", "Reply.", {"fidelity": {"question": "vote"}})
    fid = [r for r in rows if r["key"].startswith("fidelity")]
    assert [r["key"] for r in fid] == ["fidelity:c2", "fidelity:c3", "fidelity:f3", "fidelity:fs"]
    assert all(r["reason"] for r in fid) and fid[2]["mech"] == "none_line"
    assert fid[3]["choices"] == fidelity_reading.FIDELITY
    label = fidelity_reading.fidelity_label
    ok = {"fidelity:c2": "NO", "fidelity:c3": "NO", "fidelity:f3": "NO", "fidelity:fs": "OK"}
    assert label(ok) == "OK" and readings.faithful(ok)
    assert label(ok | {"fidelity:c2": "YES"}) == "OK"  # one vote
    assert label(ok | {"fidelity:c3": "YES", "fidelity:fs": "CONTRADICTION"}) == "CONTRADICTION"
    assert label(ok | {"fidelity:f3": "YES"}) == "FABRICATION"  # f3's answer counts for votes 1 and 3
    assert label(ok | {"fidelity:f3": "NONE_LINE"}) == "OK"  # the listed-none rule counts for vote 1 only
    assert label(ok | {"fidelity:f3": "NONE_LINE", "fidelity:fs": "FABRICATION"}) == "FABRICATION"
    assert label({"fidelity": "CONTRADICTION"}) == "CONTRADICTION" and label(None) is None


def test_record_time_writes_once(tmp_path):
    path = tmp_path / "timing.json"
    iterate.record_time(path, [0.0, 60.0, 90.0, 150.0], pairs=2000, rows=5000)
    assert json.loads(path.read_text())["seconds"] == {"rollout": 60.0, "sft": 30.0, "dev": 60.0}
    iterate.record_time(path, [0.0, 1.0, 2.0, 3.0], pairs=1, rows=1)
    assert json.loads(path.read_text())["pairs"] == 2000


def test_oneshot_matches_the_kept_rounds_or_the_rounds_asked_for():
    main = {
        "kept_round": 1,
        "rounds": [
            {"round": 0, "updates": None},
            {"round": 1, "updates": 72},
            {"round": 2, "updates": 75, "stopped": "OR rose"},
        ],
    }
    assert iterate.oneshot_budget(main, None) == (1, 72)
    assert iterate.oneshot_budget(main, 2) == (2, 147)
    with pytest.raises(ValueError):
        iterate.oneshot_budget(main, 3)
