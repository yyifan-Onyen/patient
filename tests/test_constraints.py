from ocd_bench import constraints
from ocd_bench.schema import assemble, bundle_problems


def _item(family, a, b, meta=None, pole=None):
    return {"family": family, "line_a": a, "line_b": b, "meta": meta or {}, "pole": pole}


def test_length_ratio_bounds():
    assert constraints.pair_problems(_item("R1", "one two three four", "one two three")) == []
    problems = constraints.pair_problems(_item("R1", "one two three four five six seven", "one two three"))
    assert any("length ratio" in p for p in problems)


def test_identical_and_empty_lines_fail():
    assert constraints.pair_problems(_item("R1", "same words here", "same words here")) == ["identical lines"]
    assert constraints.pair_problems(_item("R1", "", "x")) == ["empty line"]


def test_r7_jargon_must_be_on_bad_side_only():
    good = "We face the worry slowly and wait for it to fade."
    bad = "We will use response prevention so SUDS drop."
    assert constraints.pair_problems(_item("R7", good, bad)) == []
    problems = constraints.pair_problems(_item("R7", bad, good))
    assert "R7 good line uses a jargon term" in problems
    assert "R7 bad line uses no listed jargon term" in problems


def test_r8_detail_swap():
    meta = {"detail_right": "three", "detail_wrong": "ten"}
    said = [{"speaker": "patient", "text": "I check it three times."}]
    ok = _item("R8", "So you check three times.", "So you check ten times.", meta) | {"prefix": said}
    assert constraints.pair_problems(ok) == []
    swapped = _item("R8", "So you check ten times.", "So you check three times.", meta) | {"prefix": said}
    assert len(constraints.pair_problems(swapped)) == 2
    unsaid = ok | {"prefix": [{"speaker": "patient", "text": "I check it a few times."}]}
    assert constraints.pair_problems(unsaid) == [
        "R8 detail_right must be what the patient just said (and detail_wrong not)"
    ]


def test_jargon_match_is_whole_words():
    assert not constraints.has_term("I erupted in anger", ["ERP"])
    assert constraints.has_term("We'll do ERP together", ["ERP"])


def test_bundle_checks_and_assembly(bundle):
    assert bundle_problems(bundle, "dev") == []
    card, items = assemble(bundle, "dev")
    assert card["patient_id"] == "dev-001" and card["split"] == "dev"
    assert len(items) == 7
    r8 = next(it for it in items if it["family"] == "R8")
    assert r8["line_a"].endswith("three times.") and r8["prefix"][-1]["speaker"] == "patient"
    null = next(it for it in items if it["family"] == "R0")
    assert null["base_family"] == "R4" and null["pole"] == "good"
    assert all(not constraints.pair_problems(it) for it in items)


def test_bundle_detects_bad_counts(bundle):
    bundle["card"]["facts"][0]["disclosure"] = "on_ask"
    bundle["opening"] = bundle["opening"][:4]
    problems = bundle_problems(bundle, "dev")
    assert any("disclosure counts" in p for p in problems)
    assert any("opening: 4 turns" in p for p in problems)
    assert bundle_problems(bundle, "train")  # train needs two pairs per family


def test_generation_example_passes_every_rule():
    import json
    from pathlib import Path

    example = json.loads((Path(__file__).parents[1] / "ocd_bench/generation/example_bundle.json").read_text())
    assert bundle_problems(example, "dev") == []
    _, items = assemble(example, "dev")
    assert all(constraints.pair_problems(it) == [] for it in items)


def test_parse_answer_takes_the_last_allowed_label():
    from ocd_bench.checks import parse_answer

    assert parse_answer("Line A is open. Answer: NO", ["YES", "NO"]) == "NO"
    assert parse_answer("Answer: YES at first... on reflection, Answer: **no**", ["YES", "NO"]) == "NO"
    assert parse_answer("It is option B.\nAnswer: B", ["A", "B"]) == "B"
    assert parse_answer("I cannot tell.", ["YES", "NO"]) == "?"
    assert parse_answer("Answer: A", ["YES", "NO"]) == "?"


def test_r8_summaries_must_match_apart_from_the_detail():
    from ocd_bench.constraints import same_but_detail

    good = "So you check the stove four times before bed."
    assert same_but_detail(good, "So you check the stove ten times before bed.", "four times", "ten times")
    assert not same_but_detail(good, "So you check the stove ten times every night.", "four times", "ten times")


def _slot_nulls(bundle):
    para = {"good": "Could you say more about it?", "bad": "Does it happen every single day?"}
    out = []
    for fid in ("R1", "R4", "R5", "R6", "R7", "R8"):
        for pole in ("good", "bad"):
            b = para[pole]
            if fid == "R7":
                b = (
                    "We face the worry bit by bit and let it pass."
                    if pole == "good"
                    else ("We will use response prevention so your SUDS come down.")
                )
            if fid == "R8":
                b = (
                    "You check the stove three times, then."
                    if pole == "good"
                    else "You check the stove ten times, then."
                )
            out.append({"base_family": fid, "pole": pole, "b": b})
    return out


def test_slot_nulls_assemble_after_the_other_nulls_and_keep_pole_rules(bundle):
    bundle["slot_nulls"] = _slot_nulls(bundle)
    assert bundle_problems(bundle, "dev") == []
    assert bundle_problems(bundle, "train")  # slot nulls are for dev and test only
    _, items = assemble(bundle, "dev")
    nulls = [it for it in items if it["family"] == "R0"]
    assert [it["item_id"] for it in nulls] == [f"dev-001-R0-{j}" for j in range(1, 14)]
    r7_bad = next(it for it in nulls if it["base_family"] == "R7" and it["pole"] == "bad" and it["meta"].get("slot"))
    assert r7_bad["line_a"] == bundle["families"]["R7"]["pairs"][0]["bad"]
    assert r7_bad["prefix"][-1]["text"] == "I check the stove three times."
    assert all(constraints.pair_problems(it) == [] for it in items)
    # a paraphrase that drops the jargon, or swaps the R8 detail, breaks its pole
    bundle["slot_nulls"][9]["b"] = "We will wait until the worry comes down on its own."  # R7 bad
    bundle["slot_nulls"][10]["b"] = "You check the stove ten times, then."  # R8 good
    _, items = assemble(bundle, "dev")
    problems = [p for it in items for p in constraints.pair_problems(it)]
    assert "R7 bad-pole null line uses no listed jargon term" in problems
    assert "R8 good-pole null line must keep 'three' (and not 'ten')" in problems


def test_slot_nulls_must_cover_every_slot_in_order(bundle):
    bundle["slot_nulls"] = _slot_nulls(bundle)[:-1]
    assert any("one per (family, pole)" in p for p in bundle_problems(bundle, "dev"))
