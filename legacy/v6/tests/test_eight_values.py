from analysis.eight_values import baselines, listed, macros


def test_lists_keep_every_run():
    assert listed([96.48]) == r"96.5\%"
    assert listed([96.48, 83.27]) == r"96.5\% and 83.3\%"
    assert listed([1, 2, 3], unit="") == "1.0, 2.0 and 3.0"


def test_macros_average_all_runs_and_say_how_many_there_are():
    base = dict(DA=0.657)
    runs = [dict(DA=0.965, F=0.04, manner=0.28), dict(DA=0.833, F=0.03, manner=0.30)]
    text = "\n".join(macros(base, runs, [45.0, 49.0], [0.02, 0.03], [31, 38], [27, 27], [28, 29], [4.4, 3.1]))
    assert r"\newcommand{\eightDA}{89.9}" in text
    assert r"\newcommand{\eightruns}{two}" in text and "mean of two runs" in text
    assert r"\newcommand{\eightgaineach}{30.8 and 17.6}" in text
    assert r"\newcommand{\eightsecondloss}{3.1 to 4.4}" in text
    full = "\n".join(macros(base, runs + runs[:1], [45] * 3, [0.02] * 3, [31] * 3, [27] * 3, [28] * 3, [4.4] * 3))
    assert r"\newcommand{\eightnote}{}" in full and r"\newcommand{\eightsecondloss}{4.4}" in full


def test_the_note_on_baselines_disappears_once_every_seed_is_read():
    run = {"DA": 0.75}
    some = baselines({"DA": 0.65}, {"sft": [run] * 2, "dpo": [run] * 3})
    assert "10.0" in some[0] and "have two or three" in some[1]
    assert baselines({"DA": 0.65}, {"sft": [run] * 3, "dpo": [run] * 3})[1].endswith("{}")
