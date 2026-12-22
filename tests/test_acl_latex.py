"""Check table semantics independently of LaTeX and the run archive."""

from analysis.acl_latex import body_lines, cells_for_print, headings, highlights, method_name
from analysis.acl_tables import number


def test_ranking_uses_shown_mean_and_metric_direction():
    def scores(label, da, sd, overreaction):
        stat = {"DA": {"mean": da, "sd": sd}}
        return (label, number(stat, "DA", sd=True), overreaction, "1.0", "2.00", "3.0")

    rows = [
        scores("a", 0.8101, 0.05, "11.0"),
        scores("b", 0.8102, 0.01, "5.0"),
        scores("c", 0.7200, 0.02, "6.0"),
    ]
    printed = cells_for_print("ablations", rows, "lrrrrr")
    assert printed[0][1] == r"\hlfirst{$81.0_{\pm 5.0}$}"
    assert printed[1][1] == r"\hlfirst{$81.0_{\pm 1.0}$}"
    assert printed[2][1] == r"\hlsecond{$72.0_{\pm 2.0}$}"
    assert [r[2] for r in printed] == ["$11.0$", r"\hlfirst{$5.0$}", r"\hlsecond{$6.0$}"]


def test_pending_results_and_diagnostics_have_no_rank():
    rows = [("a", "82.0", "5.0", "1.0", "2.00", "3.0"), ("b", "--", "--", "--", "--", "--")]
    assert not highlights("ablations", rows)
    assert not highlights("sd", rows[:1])
    assert cells_for_print("ablations", rows, "lrrrrr")[1][1:] == ["--"] * 5


def test_wording_bands_fit_both_reports_and_leave_differences_unranked():
    for fields, rule in [(4, r"\cmidrule(lr){5-5}"), (6, r"\cmidrule(lr){6-7}")]:
        header = ["Patient", *(["metric"] * fields)]
        first, rules, second = headings("wording", header)
        assert first.count(r"\multirow") == 1
        assert rules.endswith(rule)
        assert second.count("&") == fields
        ranks = highlights("wording", [["a", *(["1.0"] * fields)]])
        assert set(ranks) == {(0, 1), (0, 2), (0, 3), (0, fields)}


def test_replicates_remain_in_seed_order():
    rows = [("A", "1", "0.5"), ("A", "2", "0.4"), ("B", "1", "0.7")]
    lines = list(body_lines("replication", rows))
    assert lines[0].startswith(r"\multirow{2}{*}{A} & 1")
    assert lines[1].startswith(" & 2")
    assert lines[2] == r"\cmidrule(l){2-3}"
    assert lines[3].startswith(r"\multirow{1}{*}{B} & 1")


def test_plot_labels_follow_the_manuscript(tmp_path):
    source = tmp_path / "example.tex"
    source.write_text(r"% \newcommand{\Ours}{\mbox{Old}}" + "\n" + r"\newcommand{\Ours}{\mbox{New Name}}")
    assert method_name(tmp_path) == "New Name"
