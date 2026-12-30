"""Rows appear only with both readings, and the seeds of one method share a label."""

import pytest

from analysis.opening_table import EIGHT, body, loss, table

FIXED = dict(yes_no=13.3, common=16.7)
AFTER = dict(base=45.2, run=34.9, delta=-10.4, ci=[-12.7, -8.1], draws=50, of=200)


def test_incomplete_runs_are_left_out():
    def read(home, kind, run, name):
        if run != EIGHT or name == "vanilla-20261209":
            return None
        if kind == "after-opening" and name.startswith("sft"):
            return None
        return FIXED if kind == "openings" else AFTER

    rows = body(read)
    assert "Qwen3-8B" in rows[0] and not any("Qwen3-4B" in r or "SFT" in r for r in rows)
    vanilla = [i for i, r in enumerate(rows) if r.startswith("Vanilla")]
    assert len(vanilla) == 1 and rows[vanilla[0] + 1].startswith(" & 2 &") and "$[-12.7,-8.1]$ & 25" in rows[-1]
    assert all(r.count("&") == 8 for r in rows if "multicolumn" not in r)
    assert table(rows)[0].startswith(r"\begin{table*}")


def test_the_sentence_in_the_paper_fails_if_a_run_keeps_the_manner():
    assert loss(lambda *a: AFTER) == [r"\newcommand{\openloss}{10.4 to 10.4}"]
    with pytest.raises(ValueError, match="every GRPO run"):
        loss(lambda home, kind, run, name: AFTER | dict(ci=[-3.0, 0.2]) if name.endswith("8") else AFTER)
