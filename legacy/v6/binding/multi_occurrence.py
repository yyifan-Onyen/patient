"""Apply a question's thresholds to noisy estimates built from diary records.

The two feature blocks separate evidence available as totals within a
single stream (including comparisons of such totals) and evidence that
requires knowing which daily records in different streams are simultaneous.
"""

import argparse
import time
from itertools import product

import numpy as np

from . import multi_daily as md
from . import multi_events as ev
from . import multi_kernel as mk
from . import multi_source as d
from .multi_events import ALL, LAST, WEEK, after_midnight, count, part, rate, ratio, trend, usable


class Totals(ev.Diary):
    def build(self):
        p, a, b, d, r, w = self.p, self.a, self.b, self.d, self.r, self.weekend
        add = self.add

        def cuts(q, order, x, *bounds):
            # Distances permit soft crossings when evidence is uncertain.
            add(q, order, x)
            for cut in bounds:
                add(q, order, x > cut, np.maximum(x - cut, 0.0))

        def percent(q, order, numer, denom, *bounds, window=ALL):
            n = count(numer * denom, window)
            total = count(denom, window)
            add(q, order, n, total, total == 0)
            cuts(q, order, ratio(n, total), *bounds)
            for cut in bounds:
                add(q, order, n - total * cut)

        add("A1", 0, r.sleep)
        for origin, dur in (
            (0, a.duration),
            (0, d.duration),
            (0, p.duration),
            (2, usable(d.duration, a.duration)),
            (2, usable((a.duration + d.duration) / 2, a.duration)),
        ):

            def days_at(night, mask=ALL, dur=dur):
                return part(night, np.isfinite(dur), mask) * dur[:, mask].shape[1]

            put = days_at(dur >= 7)
            cuts("A1", origin, put, 9.5, 19.5)
            add("A1", origin, part(dur, np.isfinite(dur)), days_at(dur > 7), days_at(dur >= 6.9))
            if dur is not p.duration:
                cuts("Ctrl2", origin, days_at(dur < 6, WEEK), 0.5, 2.5)
                add("Ctrl2", origin, days_at(dur <= 6, WEEK), days_at(dur < 5.9, WEEK))
        add("Ctrl2", 0, r.sleep)
        add("A2", 0, r.work, r.over)
        sheet = usable(b.sheet, b.focus / 60.0)
        hours = usable(sheet, a.hours)
        for order, t in (
            (0, a.hours),
            (0, b.sheet),
            (0, sheet),
            (0, p.hours),
            (0, d.focus / 60),
            (2, hours),
            (2, usable(b.sheet, a.hours)),
            (2, usable((b.sheet + a.hours) / 2, a.hours)),
        ):
            avail = np.isfinite(t)
            add("A2", order, part(t, avail), count(avail), count(t > 9), count(t >= 9))
            cuts("A2", order, part(t > 9, avail) * 30, 3.5, 7.5)
        add("A2", 0, count(a.over), count(b.over))
        for level, home in (
            (0, a.home),
            (2, np.minimum(a.home, a.meals - b.delivery)),
            (2, np.where(b.present > 0, a.meals - b.delivery, a.home)),
        ):
            cuts("A3", level, ratio(count(home), count(a.meals)), 0.399, 0.699)
            add("A3", level, rate(home), rate(a.meals))
            gaps = np.maximum(np.abs(rate(home) - r.home), np.abs(rate(a.meals) - r.meals))
            cuts("D2", max(level, 1), gaps, 1.0)
            cuts("Ctrl1", level, count(home < a.meals, WEEK), 1.5, 3.5)
        add("A3", 0, r.home, r.meals, rate(p.cooking), part(b.delivery, b.present))
        add("A3", 1, ratio(rate(a.home), r.meals))
        add("D2", 0, r.home, r.meals, rate(a.home), rate(a.meals))
        add(
            "D2", 1, rate(a.meals) - r.meals, rate(a.home) - r.home, abs(r.meals - r.home - part(b.delivery, b.present))
        )
        add(
            "Ctrl1",
            0,
            count(b.delivery > 0, WEEK),
            part(b.delivery > 0, b.present, WEEK),
            r.meals - r.home,
            count(p.cooking, WEEK),
        )

        workout = a.exercise > 0
        logged = (b.fitness > 0) | (b.exercise > 0)
        detected = d.exercise > 0
        work_hints = (a.hours > 0) | (d.focus > 30)
        self_social = a.social > 0
        in_cal = b.social > 0
        planned = p.social > 0
        active = d.minutes > 0
        all_social = self_social | in_cal
        for q in ("B2", "G1", "F2"):
            add(q, 0, r.exercise)
        for stage, trained in (
            (0, workout),
            (0, logged),
            (0, detected),
            (0, p.exercise > 0),
            (2, detected | workout),
            (2, logged | detected | workout),
        ):
            gap = rate(trained) * 7 - r.exercise
            cuts("B2", max(stage, 1), gap, -1.0, 1.0)
            add("B2", max(stage, 1), np.abs(gap), np.abs(gap) > 1)
            add("B2", stage, rate(trained))
            add("G1", stage, rate(trained))
            add("F2", stage, rate(trained))
        add("B3", 0, r.strict)
        for stage, on in (
            (0, a.worked > 0),
            (0, a.hours > 0),
            (0, b.sheet > 0),
            (0, d.focus > 0),
            (2, work_hints),
            (2, work_hints | (sheet > 0)),
        ):
            total = count(on & w)
            add("B3", stage, total, total == 0, total == 1, r.strict * (total > 1) if stage else total > 1)
            add("B3", max(1, stage), r.strict * (total == 0), r.strict * (total / count(w) > 0.15))
        add(
            "G1",
            0,
            rate(active),
            rate(a.minutes),
            part(d.minutes, active),
            count(d.present),
            count(a.walk),
            count(a.gentle),
        )
        add("G1", 0, part(a.walk, workout), part(a.gentle, workout), part(a.meditative, workout))
        percent("G1", 0, detected, active, 0.30, 0.70)
        for trained in (
            workout,
            workout & (a.walk == 0),
            workout & (a.gentle == 0),
            logged,
            detected | workout,
            (a.minutes >= 20) | detected | logged,
        ):
            percent("G1", 2, trained, active, 0.30, 0.70)
            add("G1", 2, part(trained, d.minutes > 20), part(trained, active | workout))
        add("G1", 2, count((d.minutes > 0) & (~workout)), count((d.minutes > 0) & (~logged) & (~detected)))

        for q in ("C2", "F1", "G2", "D1"):
            add(q, 0, r.social, rate(planned), rate(in_cal), rate(self_social))
        add("C2", 0, count(planned, LAST))
        add("F1", 0, count(planned))
        for channel in (a, b):
            occurs = channel.social > 0
            add("D1", 0, trend(channel.social), trend(occurs), rate(channel.social))
            add("C2", 0, count(occurs, LAST), count(channel.social, LAST))
            add("F1", 0, count(channel.social))
            add("F1", 1, count(occurs) - count(planned))
            add("C2", 1, ratio(count(occurs, LAST), count(planned, LAST)))
            for k in range(len(ev.parse.TERMS)):
                add("G2", 0, ratio(count(getattr(channel, f"activity{k}")), count(channel.social)))
        add("D1", 0, trend(planned), trend(b.present))
        add("D1", 1, trend(a.social) - trend(b.social))
        add(
            "D1",
            2,
            trend(np.maximum(a.social, b.social)),
            trend(all_social),
            trend(a.social * b.present),
            trend(a.social * (1 - b.present)),
            trend(self_social & in_cal),
        )
        add("G2", 0, rate(a.supporting), part(a.supporting, self_social), count(a.social > 1), count(b.social > 1))
        add(
            "G2",
            2,
            part(a.supporting, in_cal),
            part(all_social, planned),
            part(planned, self_social),
            part(planned, in_cal),
        )
        for flag in (
            self_social,
            in_cal,
            all_social,
            self_social & in_cal,
            np.where(b.present > 0, in_cal, self_social),
        ):
            percent("C2", 2, flag, planned, 0.2499, 0.50, window=LAST)
            cuts("F1", 2, count(flag & ~planned), 3.5, 6.5)
        add("C3", 0, r.bedtime, rate(p.bed[:, LAST]))
        for stage, bed in ((0, d.bed), (0, a.bed), (2, usable(d.bed, a.bed)), (2, usable((a.bed + d.bed) / 2, a.bed))):
            observed = np.isfinite(bed)
            add("C3", stage, part(bed, observed, LAST), count(observed, LAST))
            add("C3", max(stage, 1), part(bed, observed, LAST) - rate(p.bed[:, LAST]))
            gap = bed - p.bed
            for ind in (np.abs(gap) <= 20, gap > 20, gap < -20):
                cuts("C3", 2, part(ind, observed, LAST), 0.5)
            add(
                "C3",
                2,
                part(np.abs(gap), observed, LAST),
                np.nanmedian(gap[:, LAST], axis=1),
                np.nanmedian(np.abs(gap[:, LAST]), axis=1),
            )
            late = after_midnight(bed)
            add("E1", stage, count(late), count(late) == 0, part(bed, observed))
            for on in (
                a.hours > 8.5,
                b.sheet > 8.5,
                d.late > 0,
                (a.hours > 8.5) | (d.late > 0) | (hours > 8.5),
                self_social,
                in_cal,
                all_social,
            ):
                lvl = 0 if ((bed is a.bed) and on is self_social) else 2
                cuts("E1", lvl, part(on, late), 0.5)
        add(
            "E1",
            0,
            part(d.late, after_midnight(d.bed)),
            part(a.hours > 8.5, after_midnight(a.bed)),
            rate(a.over),
            rate(b.over),
        )
        for var in (detected, workout, logged, p.exercise, a.hours > 8.5, b.sheet > 8.5, d.focus > 510):
            add("E2", 0, count(var))
        for habit in (workout, detected, logged, workout | detected | logged, workout | detected):
            missed = (p.exercise > 0) & (~habit)
            add("E2", 2, count(missed))
            for dur in (a.hours, hours, d.focus / 60, usable(b.sheet, a.hours)):
                cuts("E2", 2, part(dur > 8.5, missed), 0.2999, 0.60)

        add("F2", 0, count(b.fitness > 0), count(d.present), count(~detected), count(b.present))
        for absent in (~detected, (~detected) & (d.present > 0), d.present == 0):
            signs = workout | (b.fitness > 0)
            for flag in (signs, workout, b.fitness > 0, logged):
                pos = count(flag & absent)
                neg = count((~flag) & absent)
                add("F2", 2, pos, pos == 0, neg, neg == 0, part(flag, absent))
        for f in (a.hours > 0, p.hours > 0, d.focus > 30, b.present == 0, np.isnan(b.sheet), b.sheet == 0):
            add("F3", 0, count(f))
        for absent in (np.isnan(b.sheet), (b.sheet == 0), b.present == 0):
            for flag in (a.hours > 0, d.focus > 30, p.hours > 0, work_hints, work_hints | (p.hours > 0)):
                pos = count(flag & absent)
                neg = count((~flag) & absent)
                add("F3", 2, pos, pos == 0, neg, neg == 0, part(flag, absent))


def bundle(rows, ix, add_old=False):
    aligned = md.shuffled(rows, ix)
    info = Totals(aligned)
    if add_old:
        earlier = ev.Diary(aligned)
        for q in d.QUESTIONS:
            for lvl, group in earlier.table[q].items():
                info.add(q, lvl, *group)
    return info


def compare(s, arm, merged):
    ix = 1 if arm == "random" else 0
    train = bundle(md.cards(s, "train"), ix, merged)
    query = bundle(md.cards(s, "dev"), ix, merged)
    x, u = md.tables(train, query, arm != "marginal")
    _, y = d.public(s, "train")
    _, v = d.public(s, "dev")
    g, h = md.basis(x, u)
    outputs = {}
    for kernel, penalty in product(["linear", "mixed", "stumps"], [0.3, 1.0]):
        outputs[(kernel, penalty)] = md.scores(y, md.combine(g, kernel), md.combine(h, kernel), "logit", penalty)
    return outputs, v


def experiment(arms):
    for arm in arms:
        start = time.monotonic()
        merged = arm == "joint"
        docs = [compare(s, arm, merged) for s in d.SEEDS]
        truth = np.concatenate([y for p, y in docs])
        print(arm, round(time.monotonic() - start, 2))
        for k in docs[0][0]:
            probs = np.concatenate([p[k] for p, y in docs])
            hit = probs.argmax(-1) == truth
            err = ((probs - mk.labels(truth)) ** 2).sum(-1)
            print(
                k,
                round(hit.mean() * 100, 2),
                round(err.mean(), 4),
                np.round(100 * hit.mean(0)).astype(int).tolist(),
                flush=True,
            )


def verify():
    raw = md.cards(d.SEEDS[0], "train")
    before = bundle(raw, 0, True)
    for j in (1, 2, 3):
        after = bundle(raw, j, True)
        for q in d.QUESTIONS:
            u, v = before.matrix(q, (0, 1)), after.matrix(q, (0, 1))
            np.testing.assert_allclose(u, v, rtol=1e-10, atol=1e-10, err_msg=q)
        print("same marginals", j, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="*", default=["aligned", "marginal", "random", "joint"])
    args = p.parse_args()
    verify()
    if args.arms != ["check"]:
        experiment(args.arms)
