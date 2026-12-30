"""Local observations for a model of rounded monthly answers.

Inputs are anonymized English notes, after multi_diary.scrub(). No event
table or private personal attributes are parsed here. Slope offsets are
engineering choices motivated by the public reporting code. Their direct
accuracy is reported as a control. The 'hidden' display ignores event names.
"""

import re
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from . import multi_diary as parser
from . import multi_events as ev
from . import title_count

DAYS = parser.N
STEPS = ("social", "exercise", "D1", "G2", "G1", "E2", "E1", "A1", "Ctrl2", "Ctrl1", "C3", "A2", "F3")
# These questions use the original reader because two meal counts or a
# profile category outside the schema would need additional latent states.
UNCHANGED = ("A3", "B3", "D2")
DISPLAYS = ("open", "hidden")


def lexicon(texts):
    return frozenset(token for text in texts for row in title_count.parse(text).agenda for token in row)


def page(text, names):
    """Keep order within each day for new title and duration channels."""
    card = parser.parse(text)
    blocks = parser.sections(text)
    subjective, objective = [parser.dates(blocks[k]) for k in parser.HEADINGS[2:4]]
    days = sorted(subjective)
    events = [title_count.titles(subjective[k]) for k in days]
    first = np.array([bool(row and row[0] in names) for row in events], float)
    follow = np.array([len(row) > 1 and row[1] in names for row in events], float)
    public_words = {t.strip() for value in objective.values() for t in re.findall(r"social event: ([^;(]+?) \(", value)}
    local = np.array([len(row) > 1 and row[1] in public_words for row in events], float)
    session = np.array([parser.numeric(r"exercise session: [^;(]+? \((\d+) min\)", objective[k]) for k in days])
    np.testing.assert_equal(np.isfinite(session), card.days["book"]["exercise"].astype(bool))
    days = dict(card.days)
    days["self"] = days["self"] | dict(named=first, listed=follow, local=local)
    days["book"] = days["book"] | dict(session=session)
    return replace(card, days=days)


def design(offset, *channels):
    """Return a fixed log-odds offset and bounded residual features."""
    assert offset.ndim == 2 and offset.shape[-1] == DAYS
    one = np.ones_like(offset)
    columns = [one]
    for v in channels:
        u = np.broadcast_to(np.asarray(v, float), offset.shape)
        columns.append(np.nan_to_num(np.clip(u, -3, 3)))
    assert np.isfinite(offset).all()
    return np.clip(offset, -11, 11), np.stack(columns, axis=-1)


def avg(x):
    return x.mean(1, keepdims=True)


def fill(a, b):
    return np.where(np.isfinite(a), a, b)


def excess(x, cutoff, width):
    return np.clip((x - cutoff) / width, -3, 3)


@dataclass
class Local:
    pilots: tuple
    shared: tuple = ()


class Notes:
    def __init__(self, cards, display="open"):
        assert display in DISPLAYS
        self.display = display
        self.self, self.plan, self.book, self.meter = [
            ev.tensor(cards, name) for name in ("self", "plan", "book", "meter")
        ]
        self.weekend = np.stack([row.weekend for row in cards])
        self.profile = SimpleNamespace(
            **{
                field: np.array([getattr(row.profile, field) for row in cards])[:, None]
                for field in vars(cards[0].profile)
            }
        )
        self.size = len(cards)
        self.summaries = {}
        self.work = self.work_design()
        self.build()

    def work_design(self):
        a, b, m = self.self, self.book, self.meter
        # Work blocks preserve minutes. Timesheets and device focus times are
        # coarser. Use them in order, and fall back to the report.
        center = fill(b.sheet, fill((m.focus - 8) / 45, a.hours + 0.8))
        center = fill(b.focus / 60, center)
        sure = (b.over > 0) | (a.over > 0) | (m.late > 0)
        log_neg = (~sure) & (np.isfinite(b.sheet) | np.isfinite(m.focus))
        return SimpleNamespace(center=center, positive=sure, negative=log_neg)

    def build(self):
        a, p, b, m, r = self.self, self.plan, self.book, self.meter, self.profile
        w = self.work
        weekend = self.weekend
        self.summaries["work"] = (w.center, w.positive, w.negative)
        # Social activity. The extra title feature is a train-calendar match.
        visible = (b.social > 0) | (a.supporting > 0)
        reported = a.social > 0
        evidence = np.where(visible, 6.0, np.where(~reported, -6.0, np.where(b.present > 0, -1.5, 0.5)))
        named = a.named if self.display == "open" else 0.0 * reported
        if self.display == "open":
            evidence = np.where(visible | (named > 0), 8.0, -7.0)
        self.social = Local(
            (
                design(
                    evidence,
                    reported,
                    b.social,
                    b.present,
                    visible,
                    named,
                    a.social > 1,
                    a.supporting,
                    weekend,
                    avg(reported),
                    p.social,
                ),
            ),
            (p.social,),
        )
        # Exercise. Distinguish short, gentle self reports that are not
        # confirmed by any independent source.
        reported = a.exercise > 0
        confirmed = (b.exercise > 0) | (b.fitness > 0) | (m.exercise > 0)
        long = (a.minutes > 25) | (a.gentle == 0)
        ambiguous = np.where((m.present > 0) | (b.present > 0), -2.0, -0.5)
        exercise = np.where(~reported, -8.0, np.where(long | confirmed, 7.0, np.where(m.present > 0, -6.0, ambiguous)))
        self.exercise = Local(
            (
                design(
                    exercise,
                    reported,
                    m.exercise,
                    m.present,
                    b.present,
                    b.exercise,
                    b.fitness > 0,
                    a.minutes > 25,
                    a.gentle,
                    excess(a.minutes, 25, 15),
                    p.exercise,
                    r.exercise / 3,
                ),
            ),
            (r.exercise[:, 0], 1 - m.exercise),
        )
        # Number of social events, which can exceed the number of active days.
        listed = a.listed if self.display == "open" else np.zeros_like(a.listed)
        local = a.local if self.display == "open" else np.zeros_like(a.local)
        second = np.where(a.social >= 3, 6.0, np.where(a.social == 2, np.where(local > 0, 1.4, -0.2), -1.4))
        self.D1 = Local(
            (design(second, a.social > 1, a.social > 2, listed, local, b.social, a.supporting, avg(a.social > 1)),)
        )
        # Voluntary vs obligatory among active days. Summaries measure
        # testimony per person, including voices reporting no activity.
        frac = a.supporting.sum(1, keepdims=True) / np.maximum(1, (a.social > 0).sum(1, keepdims=True))
        known = np.where(named > 0, 1.0, visible)
        ratio = (a.supporting.sum(1, keepdims=True) + 0.5) / (known.sum(1, keepdims=True) + 2.0)
        self.G2 = Local(
            (
                design(
                    np.where(a.supporting > 0, -7.0, 1.0 - 3 * frac),
                    a.supporting,
                    5 * frac,
                    5 * ratio,
                    a.social > 1,
                    b.social,
                    p.social,
                    avg(known),
                    avg(reported),
                    weekend,
                ),
            )
        )
        # Long sessions and recurrence on the same weekday are predictors
        # of an intentional workout.
        history = np.empty_like(a.minutes)
        for k in range(7):
            slots = confirmed[:, k::7]
            history[:, k::7] = (slots.sum(1, keepdims=True) - slots) / max(1, slots.shape[1] - 1)
        duration = fill(b.session, np.where(m.exercise > 0, m.minutes, (a.minutes - 2) / 1.1))
        ok = np.isfinite(b.session)
        rel = excess(duration, 30, 7)
        prior = 2.1 * rel + 1.3 * history - 0.4
        self.G1 = Local(
            (
                design(
                    prior,
                    rel,
                    ok,
                    ok * rel,
                    excess(a.minutes, 34, 10),
                    excess(b.session, 30, 5),
                    excess(m.minutes, 30, 8) * m.exercise,
                    history,
                    history == 0,
                    history > 0.5,
                    p.exercise,
                    p.minutes / 30,
                    r.exercise / 3,
                    avg(confirmed),
                    weekend,
                    a.gentle,
                ),
            )
        )
        # Hours, work and missing records
        nine = excess(w.center, 9, 0.8)
        near = excess(w.center, 8.5, 0.8)
        self.A2 = Local(
            (
                design(
                    np.where(w.positive, 7.0, np.where(w.negative, -7.0, 2.1 * nine)),
                    w.positive,
                    w.negative,
                    nine,
                    excess(a.hours, 8.2, 1.3),
                    excess(b.focus, 540, 30),
                    np.isfinite(b.focus),
                    b.focus > 540,
                    avg(w.positive),
                    r.over,
                    weekend,
                ),
            )
        )
        self.E2 = Local(
            (
                design(
                    np.where(w.positive, 6.0, near * 2.0),
                    near,
                    w.positive,
                    w.negative,
                    weekend,
                    b.focus > 510,
                    np.isfinite(b.focus),
                    excess(a.hours, 7.7, 1),
                    excess(b.sheet, 8.5, 0.5),
                    excess(m.focus, 390, 30),
                    avg(w.positive),
                    avg(w.center) / 6,
                ),
            )
        )
        self.F3 = Local(
            (
                design(
                    np.where((a.hours > 0.8) | (m.focus > 45) | (a.worked > 0), 7.0, np.where(weekend, -4.0, 5.0)),
                    a.hours,
                    a.worked,
                    a.hours > 0.8,
                    m.focus > 45,
                    np.isfinite(m.focus),
                    weekend,
                    p.hours / 6,
                    avg(a.hours > 0.8),
                ),
            ),
            (1 - b.present,),
        )
        # Sleep: separate duration, lateness, and clock time relative to plan.
        for name, hours, sign in (("A1", 7.0, 1.0), ("Ctrl2", 6.0, -1.0)):
            value = fill(m.duration, a.duration)
            rel = excess(value, hours, 0.39)
            setattr(
                self,
                name,
                Local(
                    (
                        design(
                            sign * 2.0 * rel,
                            rel,
                            m.present,
                            rel * m.present,
                            excess(a.duration, hours, 0.6),
                            excess(m.duration, hours, 0.3),
                            excess(avg(a.duration), hours, 0.65),
                            excess(r.sleep, hours, 0.65),
                            a.poor,
                            a.good,
                        ),
                    )
                ),
            )

        def clock(goal):
            rel_a = excess(a.bed, goal, 22.0)
            rel_d = excess(m.bed, goal, 16.0)
            rel = fill(rel_d, rel_a)
            return design(
                1.8 * rel,
                rel_a,
                rel_d,
                rel_d * m.present,
                rel,
                m.present,
                rel_a * m.present,
                avg(rel),
                avg(rel_a),
                weekend,
            )

        later = clock(p.bed + 20)
        lower = clock(p.bed - 20)
        self.C3 = Local((later, (-lower[0], lower[1])))
        self.E1 = Local(
            (
                clock(0),
                design(
                    np.where(w.positive, 5.0, -1.5),
                    w.positive,
                    w.negative,
                    near,
                    a.over,
                    avg(w.positive),
                    avg(a.over),
                    r.over,
                    weekend,
                ),
            )
        )
        # A short count over an observed meal discrepancy.
        excess_meals = a.meals - a.home
        self.Ctrl1 = Local(
            (
                design(
                    np.where(excess_meals >= 2, 4.0, np.where(excess_meals == 1, 0.8, -1.2)),
                    excess_meals,
                    a.meals,
                    a.home,
                    b.delivery,
                    b.present,
                    p.cooking,
                    excess_meals == 0,
                    excess_meals >= 2,
                    avg(excess_meals),
                    r.meals - r.home,
                ),
            )
        )
        self.planned = p.exercise

    def task(self, name, latent):
        local = getattr(self, name)
        aux = local.shared
        if name in ("D1", "G2", "E1"):
            aux = (latent["social"],)
        if name == "G1":
            aux = (latent["exercise"],)
        if name == "E2":
            aux = ((1 - latent["exercise"]) * self.planned,)
        return Local(local.pilots, aux)
