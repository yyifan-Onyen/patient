"""Pending cells, seeds and ranks of the main table on an invented report."""

import pytest

from analysis import acl_interchange, cross, recheck
from analysis.acl_tables import OURS
from analysis.cross_tables import (
    METHOD,
    ONE,
    PENDING,
    SUPPORT,
    ablation_table,
    build,
    criteria,
    main_table,
    verdict,
)

KEYS = ("DA", "accuracy", "joint", "manner", "case", "copy", "F", "OR")


def entry(names, sd=None, **values):
    return dict(seeds=names, stats={k: dict(mean=v, sd=sd) for k, v in values.items()})


def full(da, n=3):
    values = dict.fromkeys(KEYS, 0.5) | dict(DA=da)
    return entry([f"m-{i}" for i in range(n)], 0.02 if n > 1 else None, **values)


def find(lines, label, group="Qwen3-4B"):
    start = next(i for i, s in enumerate(lines) if rf"\textit{{{group}}}" in s)
    return next(s for s in lines[start:] if s.startswith(rf"\quad {label} &"))


def test_missing_rows_and_metrics_stay_pending():
    report = {"4B/vanilla": entry(["a", "b", "c"], 0.023, DA=0.915, copy=0.287, F=0.048, OR=0.131)}
    lines = main_table(report)
    assert find(lines, "Vanilla GRPO") == (
        rf"\quad Vanilla GRPO & $91.5_{{\pm 2.3}}$ & {PENDING} & {PENDING} & {PENDING} & {PENDING} & $28.7$ & $4.8$ & "
        r"$13.1$ & 3 \\"
    )
    assert find(lines, r"\Ours{} (ours)").count(PENDING) == 9
    assert find(lines, "SFT", "Qwen3-8B").count(PENDING) == 9
    assert find(lines, "Rules prompt", "Qwen3-8B").endswith(r"& n/a \\")
    assert "marks readings we do not have" in lines[1]
    assert not any(r"\hlfirst" in s for s in lines)


def test_one_seed_shows_its_count_without_a_deviation_and_complete_groups_get_ranks():
    methods = ("base", "psi", "rules", "sft", "dpo", "vanilla", METHOD)
    report = {f"8B/{m}": full(0.60 + i / 100, 1) for i, m in enumerate(methods)}
    lines = main_table(report)
    ours = find(lines, r"\Ours{} (ours)", "Qwen3-8B")
    assert r"\hlfirst{$66.0$}" in ours and r"\pm" not in ours and ours.endswith(rf"& {ONE} \\")
    assert r"\hlsecond{$65.0$}" in find(lines, "Vanilla GRPO", "Qwen3-8B")
    assert "marks a single seed" in lines[1]
    # One missing method removes the ranks of its own group only.
    report |= {f"4B/{m}": full(0.7) for m in (*methods, "anchor")}
    del report["8B/dpo"]
    lines = main_table(report)
    assert r"\hlfirst{$70.0_{\pm 2.0}$}" in find(lines, r"\Paired{}")
    assert r"\hlfirst" not in find(lines, r"\Ours{} (ours)", "Qwen3-8B")


def test_ablations_refuse_to_mix_seed_counts():
    lines = ablation_table({"4B/vanilla": full(0.918, 1)})
    assert sum(s.count(PENDING) for s in lines[2:]) == 48
    assert lines.count(r"\midrule") == 3
    with pytest.raises(ValueError):
        ablation_table({"4B/vanilla": full(0.918, 3)})


def test_figures_and_tables_read_the_same_policies():
    assert f"{cross.FOUR}/{METHOD}" == OURS and METHOD in cross.CANDIDATES
    assert f"{cross.EIGHT}/{METHOD}" in [m for m, _ in acl_interchange.GROUPS["Qwen3-8B"]]
    assert {full.rsplit("-", 1)[0] for _, label, full in recheck.ROWS if "Ours" in label} == {OURS}


def test_controls_join_the_main_table_only_with_test_results():
    assert not any("KL" in s for s in main_table({}))
    assert find(main_table({"4B/vanilla_kl": full(0.9, 1)}), "Vanilla GRPO + KL").endswith(rf"& {ONE} \\")


def runs(name, seeds, **level):
    """Invented policies: every patient has the same value per measure."""
    values = dict(DA=0.9, joint=0.2, manner=0.4, case=0.6, F=0.05, copy=0.1) | level
    by = {
        k + "_by" if k != "DA" else "per_patient": {f"p{i}": values[k] for i in range(4)}
        for k in ("DA", "joint", "manner", "case")
    }
    return {f"{name}-{s}": values | by for s in seeds}


def decided(ours=(), vanilla=(), lucky=()):
    """Ours has two seeds, Vanilla three. ``lucky`` changes only the Vanilla seeds that ours shares."""
    good = dict(joint=0.3, manner=0.6, case=0.7, copy=0.02) | dict(ours)
    base = runs("vanilla", (20261207, 20261208), **dict(vanilla) | dict(lucky))
    table = {
        ("4B", METHOD): runs(METHOD, (20261207, 20261208), **good),
        ("4B", "vanilla"): base | runs("vanilla", (20261209,), **dict(vanilla)),
        ("4B", "vanilla_kl"): runs("vanilla_kl", (20261207,)),
    }
    return criteria(build(table), "4B")


def test_decision_rule():
    assert verdict(criteria({}, "4B")) == "pending"
    result = decided()
    assert verdict(result) == "supported" and result["Best on DA too"][2] and result["Joint above KL"][2]
    assert result["Joint above sum"] is None
    # Two points of DA are tolerated for the main claim, but then ours may not be called best on DA.
    result = decided(ours=dict(DA=0.88))
    assert verdict(result) == "supported" and not result["Best on DA too"][2]
    assert verdict(decided(ours=dict(DA=0.879))) == "NOT supported"
    for change in (dict(joint=0.2), dict(manner=0.4), dict(case=0.6), dict(copy=0.1), dict(F=0.071)):
        assert verdict(decided(ours=change)) == "NOT supported"
    assert "Joint above KL" not in criteria({}, "8B") and set(SUPPORT) <= criteria({}, "8B").keys()


def test_both_baselines_have_to_be_met():
    # Copy is below the mean of all three Vanilla seeds here, but not below the two seeds that ours shares.
    assert verdict(decided(ours=dict(copy=0.05), vanilla=dict(copy=0.3), lucky=dict(copy=0.04))) == "NOT supported"
    assert verdict(decided(ours=dict(copy=0.05), vanilla=dict(copy=0.3))) == "supported"


def test_the_repeated_manner_stands_under_the_row_it_extends():
    methods = ("base", "psi", "rules", "sft", "dpo", "vanilla", "anchor")
    report = {f"4B/{m}": full(0.6) for m in methods}
    assert not any("repeated manner" in s for s in main_table(report, tested_only=True))
    report |= {"4B/remindzero": full(0.61, 1), "4B/remind": full(0.9)}
    lines = main_table(report, tested_only=True)
    places = [i for i, s in enumerate(lines) if "+ repeated manner" in s]
    assert len(places) == 2
    assert "Untrained" in lines[places[0] - 1] and lines[places[0]].endswith(r"& n/a \\")
    assert "Vanilla GRPO" in lines[places[1] - 1] and lines[places[1]].endswith(r"& 3 \\")


def test_policies_between_reaction_and_voice_close_the_4b_group():
    report = {f"{size}/{m}": full(0.6) for size in ("4B", "8B") for m in ("base", "vanilla")}
    assert not any("Identity reward" in s for s in main_table(report, tested_only=True))
    lines = main_table(report | {"4B/balanced": full(0.7), "4B/sum50_75": full(0.8)}, tested_only=True)
    at = [i for i, s in enumerate(lines) if "Identity reward &" in s or "Sum of two updates &" in s]
    eight = next(i for i, s in enumerate(lines) if r"\multicolumn" in s and "Qwen3-8B" in s)
    assert len(at) == 2 and at[1] == at[0] + 1 < eight and "Vanilla GRPO" in lines[at[0] - 1]


def test_8b_rows_with_stage_directions_say_that_they_read_the_spoken_words():
    report = {f"{size}/{m}": full(0.6) for size in ("4B", "8B") for m in ("base", "vanilla", "balanced")}
    lines = main_table(report, tested_only=True)
    four, eight = [s for s in lines if s.startswith(r"\quad Identity reward")]
    assert "ddagger" not in four and "ddagger" in eight and "spoken words alone" in "".join(lines)


def test_the_penalty_follows_vanilla_grpo_and_its_repeated_manner():
    report = {f"4B/{m}": full(0.6) for m in ("base", "vanilla", "remindzero", "remind", "kl05", "listen1")}
    lines = main_table(report, tested_only=True)
    at = next(i for i, s in enumerate(lines) if "+ KL penalty" in s)
    assert "+ listener penalty" in lines[at + 1] and sum("+ listener penalty" in s for s in lines) == 1
    assert "+ repeated manner" in lines[at - 1] and "Vanilla GRPO" in lines[at - 2]
