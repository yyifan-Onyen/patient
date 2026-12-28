"""Descriptive accounting for overlapping runs on a fixed set of boards.

Inputs are intervals in seconds on the host clock, one interval per trainer.
No inference is made about energy attributable to a task from device samples.
"""

import csv
import itertools
import math
from collections import Counter
from datetime import datetime

BOARDS = (4, 5, 6, 7)


def durations(intervals):
    """Sweep half-open intervals; a shared endpoint never counts twice."""
    events = Counter()
    for start, end in intervals:
        assert 0 < start < end and math.isfinite(start) and math.isfinite(end)
        events[start] += 1
        events[end] -= 1
    if not events:
        return dict(union=0.0, summed=0.0, overlap=0.0, maximum=0, active={})
    by_n = Counter()
    last = min(events)
    n = 0
    maximum = 0
    for now, delta in sorted(events.items()):
        if n:
            by_n[n] += now - last
        last = now
        n += delta
        maximum = max(maximum, n)
        assert n >= 0
    assert n == 0
    total = sum(k * v for k, v in by_n.items())
    union = sum(by_n.values())
    assert math.isclose(total, math.fsum(e - s for s, e in intervals), abs_tol=1.0e-5)
    assert 0 < union <= total
    return dict(
        union=union,
        summed=total,
        overlap=sum(v for k, v in by_n.items() if k > 1),
        maximum=maximum,
        active={str(k): v for k, v in sorted(by_n.items())},
    )


def inventory(rows):
    unique = {r["id"] for r in rows}
    assert len(unique) == len(rows) and unique
    assert all(r["gpu"] in BOARDS and r["seconds"] > 0 for r in rows)
    metrics = {}
    for gpu in BOARDS:
        members = [r for r in rows if r["gpu"] == gpu]
        a = durations([(r["start"], r["end"]) for r in members])
        metrics[str(gpu)] = dict(**a, n=len(members), trained=math.fsum(r["seconds"] for r in members))
    return dict(
        n=len(rows),
        per_card=metrics,
        union=sum(v["union"] for v in metrics.values()),
        summed=sum(v["summed"] for v in metrics.values()),
        overlap=sum(v["overlap"] for v in metrics.values()),
        trained=sum(v["trained"] for v in metrics.values()),
    )


def sampled(path, cards):
    """Integrate only short intervals in an independent 15-second device log."""
    groups = {c: [] for c in cards}
    assert set(cards) <= set(BOARDS)
    with path.open(newline="") as f:
        for line in csv.reader(f):
            if len(line) != 5:
                # The final row of an active logger might be incomplete.
                assert not f.read().strip()
                break
            stamp, name, memory, util, _watts = line
            x = datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f")
            assert 0 <= float(util) <= 100 and float(memory) >= 0
            groups[int(name)].append((x, float(util), float(memory)))
    result = {}
    for gpu, track in groups.items():
        assert len(track) >= 2
        elapsed = (track[-1][0] - track[0][0]).total_seconds()
        seconds = active = usage = high = memory = 0.0
        gaps = 0
        for (x, u, m), (y, v, n) in itertools.pairwise(track):
            dt = (y - x).total_seconds()
            assert dt > 0
            if dt > 30:
                gaps += 1
                continue
            seconds += dt
            active += dt * ((u > 0) + (v > 0)) / 2
            high += dt * ((u >= 80) + (v >= 80)) / 2
            usage += dt * (u + v) / 2
            memory += dt * (m + n) / 2
        assert 0 < seconds <= elapsed + 1.0e-5
        result[str(gpu)] = dict(
            samples=len(track),
            first=track[0][0].isoformat(),
            last=track[-1][0].isoformat(),
            seconds=seconds,
            gaps=gaps,
            missing=elapsed - seconds,
            positive=active,
            at_least_80=high,
            mean_used_gib=memory / seconds / 1024,
            mean_util=usage / seconds,
        )
    return result


def checks():
    assert durations([])["union"] == 0
    assert durations([(1, 3), (3, 4)])["maximum"] == 1
    a = durations([(1, 4), (2, 4), (2, 6), (5, 7), (9, 10)])
    assert (a["union"], a["summed"], a["overlap"], a["maximum"]) == (7, 12, 3, 3)
    b = inventory([dict(id=q, start=1, end=4, seconds=2, gpu=k) for q, k in enumerate((4, 4, 6))])
    assert (b["union"], b["summed"], b["trained"]) == (6, 9, 6)
    print("Nested, disjoint, touching and cross-board intervals checked.")


if __name__ == "__main__":
    checks()
