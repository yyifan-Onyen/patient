from analysis.runs_table import line, macros
from analysis.verdict import KNOWN


def reading(lost, words=20, manner=0.3):
    return dict(
        size="4B",
        DA=0.9,
        words=words,
        manner=manner,
        delta=-0.1,
        ci=[-0.2, -0.05],
        second=None,
        accuracy=40.0,
        lost=lost,
    )


def test_a_run_that_keeps_its_voice_changes_the_counts():
    rows = {k: reading(True) for k in KNOWN}
    rows["cross-4b", "vanilla-20261210"] = reading(True, words=43, manner=0.258)
    rows["cross-4b", "vanilla-20261211"] = reading(False)
    text = "\n".join(macros(rows, {"4B": 26.4}))
    assert r"{\runslost}{five of six}" in text
    assert r"{\runsfresh}{two}" in text and r"{\runsfreshlost}{one of the two}" in text
    del rows["cross-4b", "vanilla-20261211"]
    assert r"{\runslost}{all five}" in "\n".join(macros(rows, {"4B": 26.4}))
    assert r"{\runslongrun}{fourth 4B run}" in text and r"{\runslongbase}{26}" in text
    assert r"{\runslongwords}{43}" in text and r"{\runslongmanner}{25.8}" in text


def test_rows_say_whether_the_voice_is_lost():
    assert line("Seed 1", reading(False), False).endswith(r"no \\")
    assert line("Untrained", reading(False), True).endswith(r"&  \\")
