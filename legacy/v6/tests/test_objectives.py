from analysis import objectives
from analysis.objectives import line


def test_a_row_averages_the_finished_runs_and_counts_the_lost_ones():
    run = dict(DA=0.9, joint=0.2, manner=0.3, case=0.7, F=0.05, words=20, accuracy=40.0, lost=True)
    kept = dict(run, DA=0.8, manner=0.4, lost=False)
    base = {i: 0.4 for i in range(20)}
    got = line("KL", [run, kept], [{i: 0.3 for i in range(20)}, base], base)
    assert got.startswith(r"KL & 2 & $85.0$ & $20.0$ & $35.0$ & $-5.0$ $[-5.0,-5.0]$ & $40.0$")
    assert got.endswith(r"& $20$ & 1 \\")


def test_the_body_lists_a_remedy_only_when_all_its_runs_are_read(monkeypatch):
    run = dict(DA=0.9, manner=0.3, case=0.7, lost=True)
    rows = {label: names for group in objectives.BODY.values() for label, names in group.items()}
    ready = {n for label, names in rows.items() if "KL" not in label and "prompt" not in label for _, n in names}
    ready -= {n for _, n in rows["Manner repeated"]}
    monkeypatch.setattr(
        objectives, "read", lambda folder, name, size: run if name in ready | {"kl05-20261207"} else None
    )
    new = {key: 30.0 for names in rows.values() for key in names} | dict.fromkeys(objectives.UNTRAINED.values(), 57.0)
    base = dict(DA=0.6, manner=0.4, case=0.8)
    lines = "\n".join(objectives.body({"4B": base, "8B": base}, new))
    assert r"Vanilla GRPO & 6 & $90.0$ & $30.0$ & $30.0$ & $70.0$ & 6 \\" in lines
    assert "KL" not in lines and "In the prompt" not in lines and "In the weights" in lines and "57.0" in lines
