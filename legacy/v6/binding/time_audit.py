"""Timing account for completed training calls on the registered patient study.

The main and fact-update cohorts share boards with each other and with
inference. Device readings describe the whole board during the observation
window. They do not estimate the cost attributable to any single job.
"""

import argparse
import math
from collections import defaultdict
from datetime import UTC, datetime

from .card_intervals import checks, inventory, sampled
from .freeze import OUT, commit, design, identity, load, training, verified
from .positive_eval import name, names, trained

DEST = OUT / "accounting"


def cohort():
    jobs = defaultdict(set)
    for block, columns in design()["jobs"].items():
        for x in columns:
            if not x["name"].startswith(("frozen", "legacy")):
                jobs[x["name"]].add(block.split("-", 1)[1])
    assert len(jobs) == 234
    for tag, groups in sorted(jobs.items()):
        if "transfer" in groups:
            assert "core" in groups
            groups.remove("transfer")
        assert len(groups) == 1
        yield tag, next(iter(groups)), None
    for b in (4, 8):
        for arm, t in names(b):
            yield name(b, arm, t), "update", (b, arm, t)


def record(tag, group, positive):
    folder = OUT / tag
    result = folder / "done.json"
    d = load(result)
    if positive is not None:
        trained(*positive)
    else:
        training(tag)
    (launch,) = folder.glob("launch*.json")
    p = load(launch)
    assert p["gpu"] == str(d.get("gpu", p["gpu"]))
    assert p["pid"] == d.get("pid", p["pid"])
    assert p["uuid"] == d.get("uuid", p["uuid"])
    assert not d.get("restored") and not d.get("resumed")
    assert 0 < d["start"] < d["ready"] < d["end"]
    assert math.isclose(d["seconds"], d["end"] - d["ready"], abs_tol=1.0e-4)
    assert math.isclose(d["total_seconds"], d["end"] - d["start"], abs_tol=1.0e-4)
    return dict(
        id=tag,
        size=int(tag.split("-")[1]),
        group=group,
        gpu=int(p["gpu"]),
        uuid=p["uuid"].lower(),
        start=d["start"],
        end=d["end"],
        seconds=d["seconds"],
        steps=d["steps"],
        feedback=d["feedback"],
        peak=d["peak_gib"],
        meta=identity(str(result)),
        launch=identity(str(launch)),
    )


def report(final=False):
    jobs = list(cohort())
    assert len(jobs) == len({x[0] for x in jobs}) == 258
    rows = [record(*x) for x in jobs if (OUT / x[0] / "done.json").exists()]
    if final:
        assert len(rows) == len(jobs) and verified()
    labels = {(r["gpu"], r["uuid"]) for r in rows}
    assert len({g for g, u in labels}) == len({u for g, u in labels}) == len(labels)
    totals = {}
    for label, subset in [
        ("all", rows),
        ("primary", [r for r in rows if r["group"] != "update"]),
        ("update", [r for r in rows if r["group"] == "update"]),
    ]:
        value = inventory(subset)
        totals[label] = value
        print(
            label,
            len(subset),
            "trainer, process sum, union, overlap hours",
            *(round(value[k] / 3600, 3) for k in ("trained", "summed", "union", "overlap")),
        )
    cells = defaultdict(list)
    for row in rows:
        cells[f"{row['size']}-{row['group']}"].append(row)
    out = dict(totals=totals, cells={k: inventory(v) for k, v in sorted(cells.items())}, rows=rows)
    if final:
        commit(DEST / "finished-training.json", out)
    now = datetime.now(UTC)
    path = DEST / ("window-" + now.strftime("%Y%m%dT%H%M%S.%fZ") + ".json")
    log = sampled(OUT / "telemetry.csv", (6, 7))
    commit(path, dict(utc=now.isoformat(), instrument=identity(__file__), sampled=log, **out))
    print(path)
    for b, v in totals["all"]["per_card"].items():
        print(b, v["n"], round(v["union"] / 3600, 3), round(v["overlap"] / 3600, 3), v["maximum"])
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    checks()
    report(args.final)
