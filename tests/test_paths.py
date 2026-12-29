from analysis.paths import macros, path


def test_a_path_starts_untrained_and_skips_checkpoints_without_a_reading():
    stored = {"v@50": dict(DA=0.8, manner=0.4), "v": dict(DA=0.9, manner=0.3)}
    got = path("run", "v", dict(DA=0.65, manner=0.44), lambda run, name, split: stored.get(name))
    assert [u for u, *_ in got] == [0, 50, 125]
    assert got[-1][1:] == (90.0, 30.0)


def test_the_best_voice_counts_only_checkpoints_that_react_well():
    text = "\n".join(macros([[(0, 65, 42.0), (50, 80, 43.0), (125, 90, 31.0)], [(0, 65, 44.0), (125, 86, 30.0)]]))
    assert r"{\pathcount}{3}" in text and r"{\pathbelow}{2}" in text and r"{\pathbest}{31.0}" in text
