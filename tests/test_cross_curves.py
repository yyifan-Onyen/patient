"""The early-stopping figure and table on invented readings."""

from analysis import cross_curves
from analysis.cross_tables import framed, main_table


def invented(missing=()):
    names = [n for *_, ns in cross_curves.REFERENCES.values() for n in ns]
    names += [n for by in cross_curves.VANILLA.values() for n in by.values()]
    names += [n for *_, by in cross_curves.IDENTITY for n in by.values()]
    out = {}
    for i, n in enumerate(names):
        out[n] = (
            None if n in missing else dict(DA=0.6 + i / 100, joint=0.1, manner=0.3 + i / 200, case=0.5, F=0.04, OR=0.2)
        )
    return out


def test_figure_takes_complete_partial_and_empty_readings(tmp_path):
    full = invented()
    behavior_only = {n: {"DA": 0.9} for n in full}
    for i, data in enumerate((full, invented(list(full)[::3]), behavior_only, dict.fromkeys(full))):
        cross_curves.draw(data, tmp_path / f"{i}.pdf")
        assert (tmp_path / f"{i}.pdf").stat().st_size > 5000


def test_table_accounts_for_all_seven_and_marks_what_is_missing():
    lines = cross_curves.table(invented())
    body = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    assert {s.split()[0] for s in body if s[0].isdigit()} == set("3567")
    assert "stopped 1, 2 and 4 on training samples" in lines[1]
    assert not any(r"\pending" in s for s in lines)
    assert "not finished" not in lines[1]
    lines = cross_curves.table(invented([cross_curves.FULL]))
    assert not any(s.startswith("3 & 1 & 125") for s in lines) and "not finished" in lines[1]
    partial = invented()
    partial["gated-20261207@75"] = {"DA": 0.7}
    lines = cross_curves.table(partial)
    row = next(s for s in lines if s.startswith("5 & 1 & 75"))
    assert row.count(r"\pending") == 5 and "marks readings we do not have" in lines[1]


def test_text_on_intervention_three_follows_its_reading(capsys):
    assert cross_curves.three(invented([cross_curves.FULL])) == [r"\threefalse"]
    data = invented()
    data[cross_curves.FULL] = data[cross_curves.FULL] | {"DA": 0.5}
    lines = cross_curves.three(data)
    assert lines[0] == r"\threetrue" and r"\newcommand{\threeDA}{50.0}" in lines
    assert not capsys.readouterr().out
    data[cross_curves.FULL]["DA"] = 0.99
    cross_curves.three(data)
    assert "CHECK THE TEXT" in capsys.readouterr().out


def test_differences_use_both_baselines_and_each_seed():
    data = invented()
    assert cross_curves.differences(data | {"staged-20261208": None}) is None
    level = {"staged-20261207": 0.8, "staged-20261208": 0.6}
    level |= {"vanilla-20261207": 0.9, "vanilla-20261208": 0.9, "vanilla-20261209": 0.3}
    keys = ("per_patient", "joint_by", "manner_by", "case_by")
    for n, v in level.items():
        data[n] = data[n] | {k: {"a": v, "b": v} for k in keys}
    found = cross_curves.differences(data)
    assert [round(x["DA"]["delta"], 6) for x in found] == [0.0, -0.2, -0.1, -0.3]
    lines = cross_curves.difference_table(found)
    assert r"DA & $+0.0$ & $-20.0$ & $-10.0$ & $-30.0$ \\" in lines


def test_negative_framing_drops_untested_rows():
    report = {"4B/vanilla": dict(seeds=["a"], stats={"DA": dict(mean=0.9)})}
    assert (
        "SFT and DPO were not finished" in main_table(report, tested_only=True)[1]
        and "not finished" not in main_table(report)[1]
    )
    default, negative = main_table(report), main_table(report, tested_only=True)
    assert any(r"\Ours" in s for s in default) and not any(r"\Ours" in s for s in negative)
    assert any("Vanilla GRPO &" in s for s in negative)
    both = framed(default, negative)
    assert both[0] == r"\ifnegative" and both.index(r"\else") == len(negative) + 1 and both[-1] == r"\fi"
    assert framed(default, default) == default
