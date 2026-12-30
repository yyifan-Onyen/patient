from analysis.listen_rule import decide

GOOD = dict(DA=0.88, manner=0.41, lost=False)
MUTE = dict(DA=0.90, manner=0.41, lost=True)
FLAT = dict(DA=0.80, manner=0.45, lost=False)


def test_the_first_reading_decides_the_direction_and_there_is_no_third_strength():
    ask = lambda **found: decide(lambda kind: found.get(kind))  # noqa: E731
    assert ask() == "run listen1"
    assert ask(listen1=GOOD) == "chosen listen1"
    assert ask(listen1=MUTE) == "run listen3" and ask(listen1=MUTE, listen3=GOOD) == "chosen listen3"
    assert ask(listen1=FLAT) == "run listen03" and ask(listen1=FLAT, listen03=MUTE) == "none"
    assert ask(listen1=dict(GOOD, manner=0.38)) == "run listen3"
    assert ask(listen1=dict(FLAT, lost=True)) == "run listen3"  # both fall short: the voice comes first
