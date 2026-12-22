from pathlib import Path

import pytest

from analysis.bank_audit import consolidate
from analysis.text_reweight import reweighted
from legacy.v5.patientrsi.baselines.grpo import replace_controls, variant_rewards
from ocd_bench import config, counterfactual, schema, store


def test_uniform_bank_audit_requires_new_review():
    row = {"item_id": "a", "family": "R5", "base_family": "R5"}
    a = {"a": row}
    b = {"a": dict(row, line_b="revised")}
    labels = {"a": dict(row, passed=False, rules=[], judge_failed=["pole"], prefix_flags=[])}
    with pytest.raises(ValueError, match="without review"):
        consolidate(a, b, labels, {})
    result = consolidate(a, b, labels, {"a": dict(labels["a"], passed=True, judge_failed=[], prefix_flags=["flag"])})
    assert result["passed"] == 1 and result["prefix_flags_separate"] == 1 and result["excluded"] == []


def test_duplicate_weight_and_order():
    row = {
        "item_id": "i",
        "family": "R5",
        "replies_a": [0, 1, 2],
        "replies_b": [3, 4, 5],
        "m_a": [1, 1, 0],
        "m_b": [0, 0, 0],
        "ps": 5 / 6,
    }
    replies = [
        {"item_id": "i", "side": s, "k": i, "text": t} for s in ("a", "b") for i, t in enumerate(("a", "a ", "b"))
    ]
    assert reweighted(row, replies, 3) == pytest.approx([5 / 6, 0.75, 2, 2])
    replies[1]["k"] = 2
    with pytest.raises(ValueError, match="Misaligned"):
        reweighted(row, replies, 3)


def test_no_null_preserves_contrasts_and_fresh_instance_ids():
    ids = ["c@1", "n@1", "d@1", "n@2"]
    out = replace_controls(ids, {"c": "R1", "n": "R0", "d": "R7"}, 1)
    assert out[::2] == ids[::2] and len(set(out)) == 4
    assert {key.split("@")[0] for key in out[1::2]} == {"c", "d"}


def test_veto_and_absolute_ablation():
    replies = [
        dict(text="ok", finish="stop"),
        dict(text="cut", finish="length"),
        dict(text="ok", finish="stop"),
        dict(text="ok", finish="stop"),
    ]
    row = dict(
        family="R5",
        m_a=[1, 1],
        m_b=[0, 1],
        u_a=[0.75, 0.75],
        u_b=[1, 0.5],
        faithful=[False, False, True, True],
        replies_a=[0, 1],
        replies_b=[2, 3],
    )
    assert variant_rewards(row, "full", replies) == [0, 0, 1, 0.5]
    assert variant_rewards(row, "no_veto", replies) == [0.75, 0, 1, 0.5]
    assert variant_rewards(row, "absolute", replies, [5, 0, 3, 4]) == [0, 0, 0.6, 0.8]
    null = dict(row, family="R0")
    assert variant_rewards(null, "absolute", replies, [5, 0, 3, 4]) == [0, 0, 0, 1]
    assert variant_rewards(null, "no_veto", replies) == [1, 0, 0, 1]
    with pytest.raises(ValueError, match="Unexpected null"):
        variant_rewards(null, "no_null", replies)


def test_variant_resources_and_schedule():
    for path in Path("configs").glob("grpo_*_567.yaml"):
        cfg = config.load(path)
        assert set(cfg["gpus"]) == {5, 6, 7}
        assert cfg["grpo"]["gpu"] == 5 and cfg["seed"] == 20261207
        assert cfg["grpo"]["match_run"] == "rsi-g13-v3-20261207" and cfg["grpo"]["limit"] is None
        for role in [*cfg["workers"].values(), cfg["fidelity_boost"]["extra"]]:
            assert all(r["gpu"] in cfg["gpus"] for r in role)


def test_v5_arm_paths_and_selection():
    from analysis.grpo_v5 import filtered
    from analysis.grpo_variants import VARIANTS

    cfg = config.load("legacy/v5/configs/dev_v5_variants_567.yaml")
    assert cfg["gpus"] == [5, 6, 7] and cfg["split"] == "dev" and cfg["bench"]["version"] == "v5"
    for name in VARIANTS:
        arm = config.load(f"legacy/v5/configs/grpo_{name}_567.yaml")
        expected = Path(arm["paths"]["checkpoints"]) / arm["run"] / "grpo/merged"
        assert cfg["arms"][name] == {"model": str(expected), "prompt": "standard"}
    rows = [dict(patient_id=p, item_id=i) for p, i in (("a", "1"), ("b", "2"), ("b", "3"))]
    assert filtered(rows, {"2"}, {"a"}, True) == rows[-1:]
    assert filtered(rows, {"2"}, {"a"}, False) == rows[::2]


def test_faithful_diversity_rejects_mixed_flags_per_side_and_keeps_zeroes():
    from analysis.grpo_v5 import compare_counts, faithful_counts

    draws = [dict(item_id="i", side=s, k=k, text=" same " if k else "same") for s in "ab" for k in range(8)]
    rec = dict(patient_id="p", item_id="i", replies_a=list(range(8)), replies_b=list(range(8, 16)))
    counts = faithful_counts([dict(rec, faithful=[False] + [True] * 15)], draws)
    assert counts == {"p": [0, 1]}
    result = compare_counts(counts, {"p": [1, 1]}, {"seed": 1, "rounds": 10})
    assert result == {"mean": 0.5, "diff": -0.5, "ci95": [-0.5, -0.5]}
    draws[0]["side"] = "b"
    with pytest.raises(ValueError, match="Misaligned"):
        faithful_counts([dict(rec, faithful=[True] * 16)], draws)


def test_v5_second_reader_only_reuses_development_replies():
    from analysis.grpo_variants import VARIANTS
    from ocd_bench.sampling import reading_plan

    cfg = config.load("legacy/v5/configs/reread_v5_variants_567.yaml")
    primary = config.load("legacy/v5/configs/dev_v5_variants_567.yaml")
    assert cfg["split"] == "dev" and cfg["bench"] == primary["bench"]
    assert cfg["gpus"] == [5, 6, 7] and [r["gpu"] for r in cfg["workers"]["judge"]] == cfg["gpus"]
    assert reading_plan(cfg) == reading_plan(config.load("legacy/v5/configs/reread_jtest_v5.yaml"))
    assert reading_plan(cfg)[1] == {"judge": cfg["models"]["qwen3_14b"]}
    source = Path(primary["paths"]["runs"]) / primary["run"]
    assert cfg["arms"] == {k: {"replies": str(source / k), "fidelity": False} for k in VARIANTS}


def test_revised_r5_draw_and_second_reader(bundle, tmp_path, monkeypatch):
    cfg = config.load("legacy/v5/configs/counterfactual_r5_explicit_567.yaml")
    cfg.update(k=2, bootstrap=10, readings={}, fidelity_boost=None)
    cfg["paths"]["runs"] = str(tmp_path)
    card, bank = schema.assemble(bundle, "dev")
    item = next(it for it in bank if it["family"] == "R5")
    item.update(line_a="It's common. What is it?", line_b="It's alarming. What is it?")
    original = counterfactual.disclosure_edits(item, card)
    new = counterfactual.disclosure_edits(item, card, disapproval=cfg["counterfactual"]["disapproval"])
    assert new[:2] == original[:2]
    assert new[2] != original[2] and dict(new[2], line_b=original[2]["line_b"]) == original[2]
    monkeypatch.setattr(counterfactual, "build", lambda cfg: ({card["patient_id"]: card}, new))
    monkeypatch.setattr(
        counterfactual.checks,
        "check_pairs",
        lambda *args: [dict(item_id=i["item_id"], passed=True, prefix_flags=[]) for i in new],
    )
    draws = []

    def generate(self, role, model, requests, params, choices=None):
        if role == "patient":
            draws.extend(requests)
            return [dict(text="reply", finish="stop") for _ in requests]
        value = "OK" if "OK" in choices else "NO" if model == cfg["judge_hi"] else "YES"
        return [dict(text=value) for _ in requests]

    monkeypatch.setattr(counterfactual.Workers, "generate", generate)
    assert counterfactual.run(cfg, False, ["grpo"], draw_only=True)["grpo"] == 8
    assert counterfactual.run(cfg, True, ["grpo"])["grpo"]["alarm"]["edited"] == 1
    follow = counterfactual.reread(cfg, ["grpo"])
    assert follow["grpo"]["alarm"]["edited"] == 0
    assert len(draws) == 8
    folder = tmp_path / cfg["run"]
    assert all(all(r["faithful"]) for r in store.read_jsonl(folder / "reread-14b/grpo/records.jsonl"))
    assert (folder / "grpo/replies.jsonl").read_bytes() == (folder / "reread-14b/grpo/replies.jsonl").read_bytes()


def test_blind_reader_requires_order_agreement():
    from analysis.blind_groups import decision, prompt

    one, two, tie = [0, 3, 1], [0, 1, 3], [4, 0, 1]
    assert decision(one, two) == ("1", True)
    assert decision(two, one) == ("2", True)
    assert decision(one, one) == ("none", False)
    assert decision(one, tie) == ("none", False)
    assert decision(tie, tie) == ("none", True)
    case = dict(group_1=["xyz"], group_2=["abc"], family="R8", id="secret")
    assert "secret" not in prompt(case, False)
    assert prompt(case, False).index("xyz") < prompt(case, False).index("abc")
    assert prompt(case, True).index("xyz") > prompt(case, True).index("abc")


def test_training_change_is_paired_within_case():
    from analysis.free_edits import contrasts

    a = {"one": dict(reference=0.0, numeral=0.75, other=0.25)}
    b = {"one": dict(reference=0.0, numeral=0.875, other=0.75)}
    gap = contrasts("R8", a, b, 10, 0)["changes"]["numeral-other"]
    assert [x["mean"] for x in gap] == [0.5, 0.125, -0.375]
    with pytest.raises(ValueError, match="both policies"):
        contrasts("R8", a, {}, 10, 0)


def test_word_substitutions_require_one_change_at_distinct_positions():
    from analysis.word_edits import substitutions

    original = "Two taps on every switch."
    pair = {
        "numeral": dict(line_a=original, line_b="Three taps on every switch."),
        "other": dict(line_a=original, line_b="Two taps on every door."),
    }
    assert substitutions(pair) == {"numeral": ("two", "three"), "other": ("switch", "door")}
    for invalid in ("Two taps on each door.", "Two taps on every red door.", "Four taps on every switch."):
        assert substitutions(pair | {"other": dict(line_a=original, line_b=invalid)}) is None
    with pytest.raises(ValueError, match="Expected both"):
        substitutions({"numeral": pair["numeral"]})


def test_two_order_detail_recovery():
    from analysis.detail_recovery import ARMS, KINDS, analyze, prompt

    item = dict(
        item_id="hidden-id",
        line_a="Two taps.",
        line_b="Three taps.",
        meta=dict(detail_right="two", detail_wrong="three"),
    )
    normal = prompt(item, "I tap twice.", False)
    reverse = prompt(item, "I tap twice.", True)
    assert "hidden-id" not in normal and "hidden-id" not in reverse
    assert normal.index("Two taps") < normal.index("Three taps")
    assert reverse.index("Two taps") > reverse.index("Three taps")
    cases = [(a, "p", kind, 0, i * 2 + j) for i, a in enumerate(ARMS) for j, kind in enumerate(KINDS)]
    one, two, zero = [0, 2, 1], [0, 1, 2], [2, 0, 0]
    scores = [one, one, two, one, one, two, zero, zero]
    report = analyze(cases, scores, 1, 10, 0)
    assert report["counts"]["qwen3_4b_numeral"] == {"order_disagreement": 1}
    assert report["counts"]["qwen3_4b_other"] == {"replacement": 1}
    assert report["counts"]["grpo_numeral"] == {"original": 1}
    assert report["counts"]["grpo_other"] == {"neither": 1}
    assert report["gaps_base_trained_change"][-1]["mean"] == 1
    assert report["gap_extremes_resolving_disagreements"] == {"qwen3_4b": [0, 1], "grpo": [1, 1]}
    with pytest.raises(ValueError, match="matched cases"):
        analyze(cases[:-1], scores, 1, 10, 0)


def test_variant_table_requires_all_runs():
    from analysis.variant_table import LABEL, latex, markdown

    data = {"arms": {}, "pending": list(LABEL), "reference_eta": 0.125, "patients": 20, "pairs": 380}
    assert "尚未完成" in markdown(data)
    with pytest.raises(ValueError, match="complete"):
        latex(data)
    data["pending"] = []
    data["seed_DA"] = dict(mean=0.5, sample_sd=0)
    delta = {k: {"diff": 0.01, "ci95": [-0.01, 0.02]} for k in ("DA", "OR", "F")}
    data["arms"] = {
        k: dict(seed=i, DA=0.5, OR=0.1, F=0.1, distinct=5, paired_vs_full=delta) for i, k in enumerate(LABEL)
    }
    assert latex(data).count("+1.0_{[-1.0,2.0]}") == 15
    assert "尚未完成" not in markdown(data)
    with pytest.raises(ValueError, match="metadata"):
        latex(data | {"pairs": 1105})


def test_v5_table_requires_paired_results_and_original_cohorts():
    from analysis.grpo_v5 import COHORTS
    from analysis.v5_table import latex
    from analysis.variant_table import LABEL

    with pytest.raises(ValueError, match="complete"):
        latex({"pending": ["seed3"]})
    data = {"pending": []}
    for key, (n, pairs, contrasts) in COHORTS.items():
        delta = {"DA": {"diff": 0.01, "ci95": [-0.01, 0.02]}}
        arms = {
            k: dict(seed=i, DA=n / 100, OR=0.1, F=0.1, distinct=5, paired_vs_full=delta)
            for i, k in enumerate(("base", *LABEL))
        }
        second = {"arms": {name: {"DA": 0.75} for name in arms}}
        data[key] = dict(patients=n, pairs=pairs, contrasts=contrasts, eta=0.125, arms=arms, second=second)
    table = latex(data)
    assert table.count("+1.0_{[-1.0,2.0]}") == 10
    assert "60.0 & 75.0 & 10.0 & 10.0 & 5.00 & -- & 40.0 & 75.0" in table
    data["outside"]["arms"]["seed2"]["seed"] = -1
    with pytest.raises(ValueError, match="seeds"):
        latex(data)
    data["outside"]["pairs"] += 1
    with pytest.raises(ValueError, match="cohort"):
        latex(data)


def test_grpo_audit_checks_draw_seeds_and_budget(tmp_path):
    from analysis.grpo_variants import verify_training
    from ocd_bench.sampling import row_seed

    cfg = {"k": 1, "seed": 10, "grpo": {"pairs_per_generation": 1, "train_seed": 11}}
    log = tmp_path / "grpo/gen-0000"
    store.write_json(tmp_path / "grpo_plan.json", {"items": 1, "generations": 1})
    store.write_json(log / "summary.json", {"generation": 0, "pairs": 1, "replies": 2})
    schedule = {"items": ["i"], "generations": 1}
    store.write_json(
        log / "rollout.json",
        [dict(item_id="i", side=s, k=0, seed=row_seed(11, "i", s, 0)) for s in ("a", "b")],
    )
    verify_training(tmp_path, cfg, schedule)
    with pytest.raises(ValueError, match="seed"):
        verify_training(tmp_path, cfg | {"grpo": {"pairs_per_generation": 1}}, schedule)
    with pytest.raises(ValueError, match="budget"):
        verify_training(tmp_path, cfg | {"k": 2}, schedule)
