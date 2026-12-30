from analysis.gate import decide


def arm(da, upper, ps, or_=0.05, f=0.05):
    return {"DA": da, "ci95": {"DA": [da - 0.05, upper]}, "PS": ps, "OR": or_, "F": f}


FLAT = {f: 0.55 for f in ("R1", "R4", "R5", "R6", "R7", "R8")}


def test_core_question_holds_when_the_untrained_4b_barely_responds():
    out = decide({"qwen3_4b": arm(0.56, 0.62, FLAT)})
    assert out["outcome"] == "train" and out["row"] == 1 and len(out["train_families"]) == 6


def test_stop_when_the_untrained_4b_already_responds():
    out = decide({"qwen3_4b": arm(0.78, 0.83, dict(FLAT, R1=0.9))})
    assert out["outcome"] == "stop" and out["train_families"] == []


def test_in_between_drops_families_at_or_above_085():
    ps = dict(FLAT, R7=0.86, R8=0.90, R1=0.72)
    out = decide({"qwen3_4b": arm(0.66, 0.72, ps)})
    assert out["outcome"] == "partial" and out["exploratory_families"] == ["R7", "R8"]
    assert "R1" in out["train_families"]


def test_rules_prompt_and_8b_notes():
    arms = {
        "qwen3_4b": arm(0.56, 0.62, FLAT),
        "qwen3_4b_rules": arm(0.80, 0.85, FLAT, or_=0.07, f=0.07),
        "qwen3_8b": arm(0.76, 0.80, FLAT),
    }
    notes = decide(arms)["notes"]
    assert any(n.startswith("row 4") for n in notes) and any(n.startswith("row 5") for n in notes)
    arms["qwen3_4b_rules"] = arm(0.80, 0.85, FLAT, or_=0.20)
    assert not any(n.startswith("row 4") for n in decide(arms)["notes"])
