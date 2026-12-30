import numpy as np

from analysis import classifier as c

STYLE = {f"p{i}": c.ORDER[i % 4] for i in range(40)}


def replies(marked):
    rng, words = np.random.default_rng(0), ["well", "maybe", "today", "home", "work", "again", "think", "about"]
    marks = dict(zip(c.ORDER, ["plainly", "um", "ugh", "sorry"], strict=True))
    return [
        dict(patient=p, text=" ".join([*rng.choice(words, 6), marks[s] if marked else "fine"]))
        for p, s in STYLE.items()
        for _ in range(20)
    ]


def test_finds_marked_manners_and_nothing_in_equal_ones():
    assert np.mean(list(c.score(replies(True), STYLE).values())) > 0.98
    assert abs(np.mean(list(c.score(replies(False), STYLE).values())) - 0.25) < 0.07
    assert abs(np.mean(list(c.score(replies(True), STYLE, words=6).values())) - 0.25) < 0.07  # the mark is cut off


def test_folds_hold_every_manner_equally_and_keep_patients_whole():
    fold = c.folds(STYLE)
    assert set(fold) == set(STYLE)
    for f in range(c.FOLDS):
        assert [sum(STYLE[p] == s for p, g in fold.items() if g == f) for s in c.ORDER] == [2, 2, 2, 2]


def test_tokens_keep_the_first_words_with_punctuation():
    assert c.tokens("I'm fine. Really fine!", 2) == ["i'm", "fine", ".", "i'm fine", "fine ."]


def test_a_source_policy_trains_the_classifier_without_held_out_patients(monkeypatch):
    marked, plain = replies(True), replies(False)
    assert np.mean(list(c.score(marked, STYLE, source=marked).values())) > 0.98
    assert abs(np.mean(list(c.score(plain, STYLE, source=marked).values())) - 0.25) < 0.07
    given = []
    monkeypatch.setattr(c, "predict", lambda train, labels, test: given.append(len(train)) or np.zeros(len(test), int))
    c.score(plain, STYLE, source=marked)
    assert given == [640] * c.FOLDS  # 32 of 40 patients in every fold


def test_inputs_leave_out_the_description_of_the_manner():
    parts, style = c.inputs("dev")
    assert set(style.values()) == set(c.ORDER) and all(parts.values())
    told = " ".join(r["text"] for rows in parts.values() for r in rows)
    assert not any(v in told for v in c.STYLES.values())
