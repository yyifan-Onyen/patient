"""The late development table on invented readings."""

from analysis.cross_repeat import COLUMNS, body, table

FULL = {k: 0.5 for k, _ in COLUMNS} | {"words": 12.34}


def test_missing_and_partial_readings_are_left_out():
    groups = (("A", [("x", 50, "r", "full"), ("y", None, "r", "partial")]), ("B", [("z", 1, "r", "none")]),
              ("C", [("w", None, "r", "full")]))  # fmt: skip
    readings = {"full": FULL, "partial": {"DA": 0.5}}
    rows = body(groups, lambda run, name: readings.get(name))
    assert [r for r in rows if "multicolumn" in r] == [
        r"\multicolumn{9}{@{}l}{A} \\",
        r"\multicolumn{9}{@{}l}{C} \\",
    ]
    assert rows.count(r"\midrule") == 1 and rows[0] != r"\midrule"
    assert rows[1] == r"x & 50 & $50.0$ & $50.0$ & $50.0$ & $50.0$ & $50.0$ & $50.0$ & $12.3$ \\"
    assert rows[-1].startswith("w & -- &")


def test_every_row_has_as_many_cells_as_the_header():
    lines = table(body((("A", [("x", 1, "r", "full")]),), lambda *a: FULL))
    header = next(x for x in lines if "textbf{Run}" in x)
    row = next(x for x in lines if x.startswith("x &"))
    spec = next(x for x in lines if x.startswith(r"\begin{tabular*}"))
    assert header.count("&") == row.count("&") == 1 + len(COLUMNS)
    assert "l" + "c" * (1 + len(COLUMNS)) + "@{}" in spec
