"""Parse the *rendered English document* into anonymous dated observations.

There is no structured source, event table, derivation, difficulty or latent
persona type at this interface. The parser is specific to the public English
renderer's headings and bullet vocabulary. Profile names and identifying
attributes are discarded. We retain relative day and weekend membership.
"""

import datetime
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

HEADINGS = (
    "Long-Term Background and Habits",
    "Plans and Intentions",
    "Daily Self-Reports",
    "Objective Records",
    "Device and Activity Records",
)
TERMS = (
    "art gallery opening",
    "bar trivia",
    "birthday dinner",
    "board game night",
    "book club",
    "called a friend",
    "church gathering",
    "coffee with a colleague",
    "coworking session",
    "dinner with friends",
    "family brunch",
    "grabbed coffee with someone",
    "group hike",
    "late-night drinks",
    "live music night",
    "neighborhood walk",
    "networking meetup",
    "pickup basketball",
    "quiet dinner at home",
    "video call with friends",
    "went for a walk with a friend",
)
# The time windows are defined by the questions. Within each window
# preserve the weekend count and the margin for each reporting stream.
N = 30
PERIOD = np.repeat(np.arange(4), [14, 2, 7, 7])
MISSING = float("nan")
SOURCES = ("plan", "self", "book", "meter")


@dataclass(frozen=True)
class Profile:
    bedtime: float
    sleep: float
    exercise: float
    meals: float
    home: float
    work: float
    over: float
    social: float
    strict: float


def numeric(pattern, s, default=MISSING):
    r = re.search(pattern, s)
    return float(r[1]) if r else default


def clock(pattern, s):
    r = re.search(pattern, s)
    if not r:
        return MISSING
    time = int(r[1]) * 60 + int(r[2])
    # Relative to midnight. A clock before noon denotes the next day.
    return float((time + 720) % 1440 - 720)


def header(p):
    return Profile(
        clock(r"bed around (\d\d):(\d\d)", p),
        numeric(r"sleeps about ([\d.]+) hours", p),
        numeric(r"exercises about ([\d.]+) days", p),
        numeric(r"averages ([\d.]+) meals", p),
        numeric(r"about ([\d.]+) of those are home-cooked", p),
        numeric(r"works about ([\d.]+) hours", p),
        numeric(r"overtime on about (\d+)%", p) / 100,
        numeric(r"socially active about ([\d.]+) days", p),
        float("maintains strict work-life boundaries" in p),
    )


def titles(names):
    result = {f"activity{i}": names.count(t) for i, t in enumerate(TERMS)}
    result["unlisted"] = len(names) - sum(result.values())
    return result


def report(text):
    self_social = re.search(r"\bSocial: ([^.]+)\.", text)
    events = [] if not self_social or self_social[1] == "no activities" else self_social[1].split(", ")
    return dict(
        bed=clock(r"went to bed at (\d\d):(\d\d)", text),
        duration=numeric(r"slept ([\d.]+) hours", text),
        poor="quality poor" in text,
        good="quality good" in text,
        exercise="Exercise: none." not in text,
        walk="Exercise: walking," in text,
        gentle=any(("Exercise: " + w + ",") in text for w in ("walking", "stretching", "yoga")),
        meditative=any(("Exercise: " + w + ",") in text for w in ("stretching", "yoga")),
        minutes=numeric(r"Exercise: [^,.]+, (\d+) minutes", text, 0),
        meals=numeric(r"Diet: (\d+) meals", text),
        home=numeric(r"(\d+) home-cooked", text),
        hours=numeric(r"Work: ([\d.]+) hours", text),
        over=", overtime" in text,
        worked="worked on weekend" in text,
        social=len(events),
        supporting="Was supporting someone else" in text,
        **titles(events),
    )


def plan(text):
    return dict(
        bed=clock(r"Planned bedtime (\d\d):(\d\d)", text),
        duration=numeric(r"targeting ([\d.]+) hours", text),
        exercise="No workout planned" not in text,
        minutes=numeric(r" for (\d+) minutes", text, 0),
        hours=numeric(r"Work capped at ([\d.]+) hours", text),
        end=clock(r"finish by (\d\d):(\d\d)", text),
        cooking="Home-cooked food prioritized" in text,
        social="Social activity planned" in text,
    )


def book(text):
    events = [t.strip() for t in re.findall(r"social event: ([^;(]+?) \(", text)]
    return dict(
        present="Records unavailable" not in text,
        sheet=numeric(r"Timesheet: ([\d.]+) hours logged", text),
        over="overtime reported" in text,
        focus=numeric(r"work block \([^(),]+, (\d+) min", text),
        delivery=numeric(r"(\d+) food delivery purchase", text, 0),
        coffee=numeric(r"(\d+) coffee purchase", text, 0),
        fitness=numeric(r"(\d+) fitness purchase", text, 0),
        exercise="exercise session" in text,
        social=len(events),
        **titles(events),
    )


def meter(text):
    return dict(
        present="Records unavailable" not in text,
        bed=clock(r"Sleep tracker: bed (\d\d):(\d\d)", text),
        duration=numeric(r"wake \d\d:\d\d, ([\d.]+) hours", text),
        minutes=numeric(r"(\d+) active minutes", text),
        exercise=", workout detected" in text,
        focus=numeric(r"Work session: (\d+) minutes", text),
        late="finished late" in text,
    )


def sections(s):
    parts = re.split(r"^## +([^\n]+)\n", s.strip().replace("\r", "") + "\n", flags=re.M)
    assert not parts[0].strip() and len(parts) == 11
    index = dict(zip(parts[1::2], parts[2::2], strict=True))
    assert set(index) == set(HEADINGS)
    return index


def dates(body):
    lines = re.split(r"^#### +(\d{4}-\d\d-\d\d) +\(\w+\)\s*", body, flags=re.M)
    assert not lines[0].strip()
    pairs = [(datetime.date.fromisoformat(k), v) for k, v in zip(lines[1::2], lines[2::2], strict=True)]
    assert len(pairs) == len(dict(pairs)) == N
    return dict(pairs)


@dataclass(frozen=True)
class Card:
    profile: Profile
    weekend: np.ndarray
    days: dict


def parse(text):
    parts = sections(text)
    p = header(parts[HEADINGS[0]])
    ref = None
    streams = {}
    for name, title, reader in zip(SOURCES, HEADINGS[1:], (plan, report, book, meter), strict=True):
        by_date = dates(parts[title])
        days = sorted(by_date)
        assert (days[-1] - days[0]).days == N - 1
        if ref is None:
            ref = days
        assert days == ref
        fields = defaultdict(list)
        for key in days:
            row = reader(by_date[key])
            for field, count in row.items():
                fields[field].append(float(count))
        streams[name] = {k: np.asarray(v, dtype=float) for k, v in fields.items()}
        assert all(len(v) == N for v in fields.values())
    return Card(p, np.array([t.weekday() >= 5 for t in ref]), streams)


def scrub(text, reverse=False):
    """Remove the entire first biographical paragraph, retain habits and remove trait content except work."""
    doc = sections(text)
    public = []
    for header, block in doc.items():
        if header == HEADINGS[0]:
            lines = block.splitlines()
            kept = [r for r in lines if r.startswith(("Sleep habits:", "Exercise:", "Diet:", "Work:", "Social life:"))]
            if "maintains strict work-life boundaries" in block:
                kept.append("maintains strict work-life boundaries")
            body = "\n".join(kept)
        elif reverse:
            rows = dates(block)
            body = "\n".join(f"#### {d} ({d:%A})\n" + v.strip() for d, v in sorted(rows.items(), reverse=True))
        else:
            body = block
        public.append("## " + header + "\n" + body.strip())
    return "\n\n".join(public[:: -1 if reverse else 1])


def permute(card, rng):
    """Shuffle dates independently per source, preserving complete daily records."""
    label = PERIOD * 2 + card.weekend.astype(int)
    out = {}
    for s in SOURCES:
        ids = np.arange(N)
        for k in np.unique(label):
            take = label == k
            ids[take] = rng.permutation(ids[take])
        assert np.array_equal(label, label[ids]) and len(set(ids)) == N
        out[s] = {name: a[ids] for name, a in card.days[s].items()}
    return Card(card.profile, card.weekend, out)


def check(a, b):
    np.testing.assert_allclose(list(vars(a.profile).values()), list(vars(b.profile).values()), equal_nan=True)
    assert np.array_equal(a.weekend, b.weekend)
    for name in a.days:
        assert tuple(a.days[name]) == tuple(b.days[name])
        for k, v in a.days[name].items():
            assert np.array_equal(v, b.days[name][k], equal_nan=True)
