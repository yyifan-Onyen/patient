"""Summarize a shared four-board window from two local, immutable CSV snapshots.

Rows are timestamp, index, memory.used, utilization.gpu and power.draw from
nvidia-smi. Local timestamps are from the host's America/New_York clock.
A value describes a short sample. Interpolating can only estimate energy.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from zoneinfo import ZoneInfo

ZONE = ZoneInfo("America/New_York")
GAP = 30
FORMAT = "%Y-%m-%dT%H:%M:%SZ"
BOARDS = ((4, 5), (6, 7))


def checksum(buf):
    return hashlib.sha256(buf).hexdigest()


def point(line):
    ts, device, mib, pct, watts = line
    utc = datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=ZONE).astimezone(UTC)
    card, mem, use, w = int(device), int(mib), int(pct), float(watts)
    assert 0 <= mem <= 81920 and 0 <= use <= 100 and 0 <= w < 1100
    return card, (utc.timestamp(), mem, use, w)


def read(path, cards):
    buf = path.read_bytes()
    assert buf.endswith(b"\n")
    data = {v: [] for v in cards}
    for line in csv.reader(io.StringIO(buf.decode("ascii")), skipinitialspace=True):
        board, p = point(line)
        assert board in cards
        if data[board]:
            assert data[board][-1][0] < p[0]
        data[board].append(p)
    assert all(data.values())
    return checksum(buf), data


def integrate(samples, start, stop):
    assert samples[0][0] <= start < stop <= samples[-1][0]
    by_time = len(samples)
    power = []
    util = []
    duration = []
    largest = 0.0
    for (t, _, u, w), (s, _, v, z) in itertools.pairwise(samples):
        a = max(t, start)
        b = min(s, stop)
        if a >= b:
            continue
        dt = s - t
        largest = max(largest, dt)
        if dt > GAP:
            continue
        right = ((a - t) + (b - t)) / (2 * dt)
        width = b - a
        assert 0 <= right <= 1 and 0 < width <= dt
        power.append(width * (w + right * (z - w)))
        util.append(width * (u + right * (v - u)))
        duration.append(width)
    assert by_time > 1
    records = [v for v in samples if start <= v[0] < stop]
    covered = math.fsum(duration)
    assert 0 < covered <= stop - start + 1e-5
    return dict(
        samples=len(records),
        largest_s=largest,
        observed_h=covered / 3600,
        omitted_s=max(0.0, stop - start - covered),
        mean_util=math.fsum(util) / covered,
        mean_w=math.fsum(power) / covered,
        kwh=math.fsum(power) / 3600000,
        sample_util=fmean(v[2] for v in records),
        sample_w=fmean(v[3] for v in records),
        zero=sum(v[2] == 0 for v in records),
        peak_mib=max(v[1] for v in records),
    )


def test():
    x = [(t, 100 + t, t, 120 + 7 * t) for t in (0, 6, 23, 34, 52)]
    got = integrate(x, 3, 41)
    assert got["samples"] == 3 and got["peak_mib"] == 134
    assert abs(got["mean_util"] - 22) < 1.0e-10
    assert abs(got["kwh"] - 38 * (120 + 7 * 22) / 3600000) < 1.0e-12
    dropped = integrate([*x, (90, 200, 10, 100), (100, 200, 10, 100)], 0, 100)
    assert dropped["omitted_s"] == 38 and dropped["largest_s"] == 38
    assert (
        point(["2026/12/28 10:00:00.000", "6", "15322", "90", "450.18"])[1][0]
        == datetime(2026, 12, 28, 15, tzinfo=UTC).timestamp()
    )


def summary(root, begin, end):
    a, b = [datetime.strptime(t, FORMAT).replace(tzinfo=UTC).timestamp() for t in (begin, end)]
    intervals = {}
    inputs = {}
    for boards in BOARDS:
        name = "boards-" + "-".join(map(str, boards)) + ".csv"
        inputs[name], data = read(root / name, boards)
        for board, points in data.items():
            intervals[str(board)] = integrate(points, a, b)
    assert set(intervals) == set("4567")
    payload = dict(
        window=[begin, end],
        cards=intervals,
        files=inputs,
        cutoff_s=GAP,
        allocated_h=4 * (b - a) / 3600,
        observed_h=math.fsum(v["observed_h"] for v in intervals.values()),
        kwh=math.fsum(v["kwh"] for v in intervals.values()),
        script=checksum(Path(__file__).read_bytes()),
    )
    dump = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    dest = root / "summary.json"
    if dest.exists():
        assert dest.read_bytes() == dump
    else:
        with dest.open("xb") as f:
            f.write(dump)
    print(
        begin,
        end,
        "allocated/observed hours, kWh",
        *(round(payload[v], 5) for v in ("allocated_h", "observed_h", "kwh")),
    )
    for i, c in intervals.items():
        print(
            i,
            "samples, zeros, peak MiB, mean %, sample %, W, kWh, omitted s",
            *(
                round(c[k], 3)
                for k in ("samples", "zero", "peak_mib", "mean_util", "sample_util", "mean_w", "kwh", "omitted_s")
            ),
        )
    print(checksum(dump))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("local", type=Path)
    parser.add_argument("start")
    parser.add_argument("end")
    args = parser.parse_args()
    test()
    summary(args.local, args.start, args.end)
