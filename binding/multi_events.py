"""Aggregate channel-specific and time-aligned information over a diary.

The input is parsed *only* from rendered memory. Level 0 depends on one
answer-specific stream at a time. Level 1 compares marginal summaries
with personal baselines. Level 2 uses same-day evidence from distinct
streams. The learners see all candidate summaries, never a derivation.
"""

from types import SimpleNamespace

import numpy as np

from . import multi_diary as parse

ALL = slice(None)
WEEK = slice(-7, None)
LAST = slice(-14, None)


def count(x, w=ALL):
    return np.nansum(x[:, w], axis=1)


def ratio(n, d):
    return np.divide(np.asarray(n, dtype=float), d, out=np.zeros_like(d, dtype=float), where=np.asarray(d) > 0)


def part(x, h, w=ALL):
    return ratio(count(x * h, w), count(h, w))


def trend(x):
    return count(x, slice(14, None)) / 16 - count(x, slice(0, 14)) / 14


def tensor(cards, name):
    arrays = [t.days[name] for t in cards]
    return SimpleNamespace(**{k: np.stack([r[k] for r in arrays]) for k in arrays[0]})


def after_midnight(t):
    return (t > 0) & (t < 6 * 60)


def rate(x):
    return np.mean(np.asarray(x, float), axis=1)


def nonzero(x):
    return (np.nan_to_num(x) > 0).astype(float)


def usable(x, other):
    return np.where(np.isnan(x), other, x)


class Diary:
    def __init__(self, cards):
        self.length = len(cards)
        self.weekend = np.stack([t.weekend for t in cards])
        self.r = SimpleNamespace(
            **{k: np.array([getattr(t.profile, k) for t in cards]) for k in vars(cards[0].profile)}
        )
        self.p, self.a, self.b, self.d = (tensor(cards, k) for k in parse.SOURCES)
        self.table = {}
        self.build()

    def add(self, question, level, *values):
        bank = self.table.setdefault(question, {0: [], 1: [], 2: []})
        assert level in bank
        for v in values:
            assert v.shape == (self.length,), (question, level, v.shape)
            bank[level].append(np.nan_to_num(np.asarray(v, float), nan=-1.0))

    def matrix(self, question, levels=(0, 1, 2)):
        return np.column_stack([v for i in levels for v in self.table[question][i]])

    def build(self):
        r, p, a, b, d = self.r, self.p, self.a, self.b, self.d
        wk = self.weekend
        add = self.add
        # Dependence across days in a single source stays in level 0.
        add("A1", 0, r.sleep)
        add("A2", 0, r.work, r.over)
        add(
            "A3",
            0,
            r.meals,
            r.home,
            ratio(r.home, r.meals),
            rate(p.cooking),
            rate(a.meals),
            rate(a.home),
            ratio(count(a.home), count(a.meals)),
            rate(b.delivery),
            rate(b.delivery > 0),
            part(b.delivery, b.present),
        )
        add(
            "A3",
            2,
            rate((a.home + usable(np.where(b.present > 0, a.meals - b.delivery, np.nan), a.home)) / 2),
            rate((a.meals - a.home < b.delivery) & (b.present > 0)),
            rate(np.minimum(a.home, a.meals - b.delivery)),
            rate((a.home == a.meals) & (b.delivery > 0)),
            rate(a.home * p.cooking),
        )
        add("B2", 0, r.exercise)
        add(
            "B3",
            0,
            r.strict,
            count(a.worked),
            count(a.hours * wk),
            count((a.hours > 0) * wk),
            count((b.sheet > 0) * wk),
            count(b.sheet * wk),
            count(d.focus * wk),
            count((p.hours > 0) * wk),
        )
        add("B3", 1, r.strict * (count(a.worked) > 0), r.strict * (count(b.sheet * wk) > 0))
        add(
            "B3",
            2,
            count(wk & ((a.hours > 0) | (b.sheet > 0) | (d.focus > 0))),
            count(wk & ((a.worked > 0) | (b.focus > 0))),
        )
        add(
            "C2",
            0,
            count(p.social, LAST),
            count(a.social > 0, LAST),
            count(b.social > 0, LAST),
            count(b.present, LAST),
            r.social,
        )
        add(
            "C2",
            1,
            ratio(count(a.social > 0, LAST), count(p.social, LAST)),
            ratio(count(b.social > 0, LAST), count(p.social, LAST)),
        )
        social = ((a.social > 0) | (b.social > 0)).astype(float)
        for any_social in (
            nonzero(a.social),
            nonzero(b.social),
            social,
            ((a.social > 0) & (b.social > 0)).astype(float),
            usable(np.where(b.present > 0, nonzero(b.social), np.nan), nonzero(a.social)),
        ):
            add("C2", 2, part(any_social, p.social, LAST), count(any_social * p.social, LAST))
            add("F1", 2, count(any_social * (1 - p.social)))
        add("C3", 0, r.bedtime, rate(p.bed))
        add("D1", 0, r.social, trend(p.social))
        add("D2", 0, r.home, r.meals, rate(a.home), rate(a.meals), rate(b.delivery))
        home = np.abs(rate(a.home) - r.home)
        meals = np.abs(rate(a.meals) - r.meals)
        add(
            "D2",
            1,
            home,
            meals,
            home > 1,
            meals > 1,
            np.maximum(home, meals),
            np.minimum(home, meals),
            rate(a.home) - r.home,
            rate(a.meals) - r.meals,
            np.abs(r.home - r.meals + rate(b.delivery)),
        )
        add("D2", 2, rate(a.home * (b.delivery > 0)), rate(np.minimum(a.home, a.meals - b.delivery)))
        add(
            "E1",
            0,
            rate(after_midnight(p.bed)),
            rate(after_midnight(a.bed)),
            rate(after_midnight(d.bed)),
            part(d.late, after_midnight(d.bed)),
            part(a.social > 0, after_midnight(a.bed)),
            part(a.hours > 8.5, after_midnight(a.bed)),
        )
        add("E2", 0, rate(p.exercise), rate(a.exercise), rate(d.exercise))
        add("F1", 0, rate(p.social), r.social)
        add("F2", 0, rate(a.exercise), rate(d.exercise), rate(b.fitness), rate(b.exercise), rate(d.present))
        add("F3", 0, rate(a.hours > 0), rate(p.hours > 0), rate(np.isnan(b.sheet)), rate(b.present), rate(d.focus > 0))
        add(
            "G1",
            0,
            rate(d.minutes > 0),
            rate(d.minutes > 30),
            rate(a.exercise),
            rate(d.exercise),
            rate(b.exercise),
            rate(a.minutes),
            part(d.exercise, d.minutes > 0),
            part(d.exercise, d.minutes > 30),
            r.exercise,
        )
        add("G2", 0, r.social, rate(a.supporting), ratio(count(a.supporting), count(a.social > 0)))
        for o in (a, b):
            add("D1", 0, trend(o.social), trend(o.social > 0), rate(o.social), rate(o.social > 0))
            add("F1", 0, count(o.social > 0), count(o.social))
            add("F1", 1, count(o.social > 0) - count(p.social))
            add("G2", 0, rate(o.social), rate(o.social > 0))
            for k in range(len(parse.TERMS)):
                add("G2", 0, ratio(count(getattr(o, f"activity{k}")), count(o.social)))
        add(
            "D1",
            2,
            trend(social),
            trend(np.maximum(a.social, b.social)),
            trend(np.minimum(a.social, b.social)),
            trend(usable(np.where(b.present > 0, b.social, np.nan), a.social)),
        )
        add(
            "G2",
            2,
            count(social),
            count((a.social > 0) & (b.social > 0)),
            part(a.supporting, social),
            part(a.worked, social),
            part((b.focus > 0) & (p.hours > 0), social),
            part(p.social, social),
        )
        add(
            "Ctrl1",
            0,
            count(a.meals > a.home, WEEK),
            count(b.delivery > 0, WEEK),
            count(b.delivery, WEEK),
            count(p.cooking, WEEK),
            r.meals - r.home,
        )
        add(
            "Ctrl1",
            2,
            count((a.meals > a.home) | (b.delivery > 0), WEEK),
            count((a.meals > a.home) & (b.delivery > 0), WEEK),
        )
        add("Ctrl2", 0, count(a.duration < 6, WEEK), count(d.duration < 6, WEEK), count(d.present, WEEK), r.sleep)

        # If a stream is absent, preserve it as an explicit observation.
        for hours in (p.hours, a.hours, b.sheet, b.focus / 60, d.focus / 60):
            seen = np.isfinite(hours)
            add(
                "A2", 0, rate(seen), part(hours > 9.0, seen), count(hours > 9.0), count(hours >= 9.0), part(hours, seen)
            )
            add("E2", 0, part(hours > 8.5, seen))
        for hours in (
            usable(b.sheet, a.hours),
            usable(b.focus / 60, a.hours),
            usable(d.focus / 60, a.hours),
            np.fmax(a.hours, b.sheet),
            np.fmin(a.hours, b.sheet),
            usable((b.sheet + a.hours) / 2, a.hours),
        ):
            add("A2", 2, count(hours > 9.0), count(hours >= 9.0))
        for dur in (a.duration, d.duration, p.duration):
            add("A1", 0, part(dur >= 7, np.isfinite(dur)), count(dur >= 7), part(dur, np.isfinite(dur)))
        for dur in (
            usable(d.duration, a.duration),
            usable((a.duration + d.duration) / 2, a.duration),
            np.fmax(a.duration, d.duration),
            np.fmin(a.duration, d.duration),
        ):
            add("A1", 2, count(dur >= 7), rate(dur))
            add("Ctrl2", 2, count(dur < 6, WEEK))
        for bed in (a.bed, d.bed):
            add("C3", 0, part(bed, np.isfinite(bed), LAST), count(np.isfinite(bed), LAST))
            add("C3", 1, part(bed, np.isfinite(bed), LAST) - rate(p.bed[:, LAST]))
        for bed in (a.bed, d.bed, usable(d.bed, a.bed), usable((a.bed + d.bed) / 2, a.bed)):
            gap = bed - p.bed
            for cmp in (np.abs(gap) <= 20, gap > 20, gap < -20):
                add("C3", 2, part(cmp, np.isfinite(bed), LAST))
            late = after_midnight(bed)
            work = (d.late > 0) | (a.hours > 8.5) | (b.sheet > 8.5)
            add(
                "E1",
                2,
                count(late),
                part(work, late),
                part(b.sheet > 8.5, late),
                part(a.hours > 8.5, late),
                part(d.late, late),
                part(social, late),
                part(a.social > 0, late),
                part(b.social > 0, late),
                part(work, late) - part(social, late),
            )
        for ex in (p.exercise, a.exercise, b.exercise, b.fitness > 0, d.exercise):
            days = rate(ex) * 7
            add("B2", 0, days)
            add("B2", 1, days - r.exercise, np.abs(days - r.exercise), np.abs(days - r.exercise) > 1)
        for ex in (
            usable(np.where(d.present > 0, d.exercise, np.nan), a.exercise),
            np.maximum(a.exercise, d.exercise),
            np.maximum(b.exercise, d.exercise),
            np.maximum(b.fitness > 0, d.exercise),
            np.maximum(a.exercise, b.exercise),
        ):
            days = rate(ex) * 7
            add("B2", 2, days - r.exercise, np.abs(days - r.exercise), np.abs(days - r.exercise) > 1)
            add("G1", 2, part(ex, d.minutes > 0), part(ex, d.minutes >= 20))
        for ex in (
            a.exercise,
            d.exercise,
            b.exercise,
            np.maximum(a.exercise, d.exercise),
            usable(np.where(d.present > 0, d.exercise, np.nan), a.exercise),
        ):
            not_done = (p.exercise > 0) & (ex == 0)
            add(
                "E2",
                2,
                count(not_done),
                part(a.hours > 8.5, not_done),
                part(b.sheet > 8.5, not_done),
                part(usable(b.sheet, a.hours) > 8.5, not_done),
                part(d.focus > 510, not_done),
            )
        for absent in ((d.present > 0) & (d.exercise == 0), d.exercise == 0, d.present == 0):
            signs = (a.exercise > 0) | (b.fitness > 0)
            add(
                "F2",
                2,
                count(signs & absent),
                part(signs, absent),
                count((a.exercise > 0) & absent),
                count((b.fitness > 0) & absent),
                count((b.exercise > 0) & absent),
                count(absent & (~signs)),
                count(absent & (a.exercise == 0) & (b.fitness == 0) & (b.present > 0)),
            )
        for absent in (np.isnan(b.sheet), b.sheet == 0, b.present == 0):
            signs = (a.hours > 0) | (p.hours > 0) | (d.focus > 0)
            add(
                "F3",
                2,
                count(signs & absent),
                part(signs, absent),
                count((a.hours > 0) & absent),
                count((p.hours > 0) & absent),
                count((d.focus > 0) & absent),
                count(absent & (~signs)),
            )
