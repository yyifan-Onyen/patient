"""Pending cells, seeds and ranks of the main table on an invented report."""

import pytest

from analysis.cross_tables import PENDING, ablation_table, criteria, main_table

KEYS = ("DA", "manner", "case", "copy", "F", "OR")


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
        rf"\quad Vanilla GRPO & $91.5_{{\pm 2.3}}$ & {PENDING} & {PENDING} & $28.7$ & $4.8$ & $13.1$ & 3 \\"
    )
    assert find(lines, r"\Ours{} (ours)").count(PENDING) == 7
    assert find(lines, "SFT", "Qwen3-8B").count(PENDING) == 7
    assert find(lines, "Rules prompt", "Qwen3-8B").endswith(r"& n/a \\")
    assert "do not exist yet" in lines[1]
    assert not any(r"\hlfirst" in s for s in lines)


def test_one_seed_shows_its_count_without_a_deviation_and_complete_groups_get_ranks():
    methods = ("base", "psi", "rules", "sft", "dpo", "vanilla", "cross")
    report = {f"8B/{m}": full(0.60 + i / 100, 1) for i, m in enumerate(methods)}
    lines = main_table(report)
    ours = find(lines, r"\Ours{} (ours)", "Qwen3-8B")
    assert r"\hlfirst{$66.0$}" in ours and r"\pm" not in ours and ours.endswith(r"& 1 \\")
    assert r"\hlsecond{$65.0$}" in find(lines, "Vanilla GRPO", "Qwen3-8B")
    assert "whatever the number of seeds" in lines[1]
    # One missing method removes the ranks of its own group only.
    report |= {f"4B/{m}": full(0.7) for m in (*methods, "anchor")}
    del report["8B/dpo"]
    lines = main_table(report)
    assert r"\hlfirst{$70.0_{\pm 2.0}$}" in find(lines, r"\Paired{}")
    assert r"\hlfirst" not in find(lines, r"\Ours{} (ours)", "Qwen3-8B")


def test_ablations_refuse_to_mix_seed_counts():
    lines = ablation_table({"4B/vanilla": full(0.918, 1)})
    assert sum(s.count(PENDING) for s in lines[2:]) == 25
    assert lines.count(r"\midrule") == 2
    with pytest.raises(ValueError):
        ablation_table({"4B/vanilla": full(0.918, 3)})


def test_criteria_report_missing_failed_and_met_conditions():
    report = {"4B/vanilla": full(0.90), "4B/cross": full(0.88)}
    assert criteria({}, "4B") == dict.fromkeys(("DA", "manner", "case", "copy", "F"))
    result = criteria(report, "4B")
    assert result["DA"]["met"] and result["F"]["met"]
    assert not any(result[k]["met"] for k in ("manner", "case", "copy"))
    report["4B/cross-vanilla"] = dict(seeds=[1], DA=dict(delta=-0.03, ci=[-0.04, -0.02]))
    assert not criteria(report, "4B")["DA"]["met"]
