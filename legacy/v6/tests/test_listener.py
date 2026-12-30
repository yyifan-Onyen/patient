"""The ideal listener who hears several replies of one patient."""

import numpy as np

from analysis.listener import COUNTS, arrange, heard, interval, needed, scored

MANNERS = ("a", "b", "c", "d")


def made(gap):
    """One case, twelve lines, two draws. The own manner is ``gap`` nats more likely than each of the others."""
    replies, scores = [], []
    for manner in MANNERS:
        for line in range(6):
            for side in "ab":
                for _ in range(2):
                    replies.append(dict(context=f"p1-x-{line}", manner=manner, side=side))
                    scores.append({f"{m}|{side}": gap * (m == manner) for m in MANNERS})
    return arrange(replies, scores)


def test_a_clear_voice_needs_one_reply_and_a_lost_voice_stays_at_chance():
    clear, lost = (heard(made(gap))["p1-x"] for gap in (1.0, 0.0))
    assert np.allclose(clear, 1) and needed(clear) == 1
    assert np.allclose(lost, 0.25) and needed(lost) is None


def test_weak_cues_add_up_over_replies():
    rng = np.random.default_rng(0)
    cases = made(0.0)
    for case in cases.values():
        for manner, x in case.items():
            x += rng.normal(0, 1, x.shape)
            x[..., manner] += 0.8
    curve = heard(cases)["p1-x"]
    assert len(curve) == len(COUNTS) and curve[-1] > curve[0] + 0.2


def test_interval_covers_the_mean():
    runs = [{str(i): np.full(12, i / 10) for i in range(10)} for _ in range(3)]
    low, high = interval(runs)
    assert (low < 0.45).all() and (high > 0.45).all()


def test_the_classifier_is_tested_on_cases_that_it_never_saw():
    words = dict(a="well yes of course", b="no not really", c="oh sorry sorry", d="whatever fine then")
    replies = [
        dict(case=f"p{c}", line=(f"p{c}-{n}", "a"), manner=m, text=f"{words[m]} case{c}")
        for c in range(12)
        for n in range(3)
        for m in MANNERS
        for _ in range(2)
    ]
    cases = scored(replies)
    assert len(cases) == 12 and cases["p0"][0].shape == (3, 2, 4)
    assert np.allclose(np.exp(cases["p0"][0]).sum(-1), 1)
    right = [(x.argmax(-1) == m).mean() for by in cases.values() for m, x in by.items()]
    assert np.mean(right) == 1
