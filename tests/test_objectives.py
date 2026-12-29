from analysis.objectives import line


def test_a_row_averages_the_finished_runs_and_counts_the_lost_ones():
    run = dict(DA=0.9, joint=0.2, manner=0.3, case=0.7, F=0.05, words=20, accuracy=40.0, lost=True)
    kept = dict(run, DA=0.8, manner=0.4, lost=False)
    base = {i: 0.4 for i in range(20)}
    got = line("KL", [run, kept], [{i: 0.3 for i in range(20)}, base], base)
    assert got.startswith(r"KL & 2 & $85.0$ & $20.0$ & $35.0$ & $-5.0$ $[-5.0,-5.0]$ & $40.0$")
    assert got.endswith(r"& $20$ & 1 \\")
