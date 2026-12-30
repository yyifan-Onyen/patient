"""Compare agreement with the median to compliance with the underlying practice on training controls."""

import argparse
from collections import defaultdict
from statistics import mean, median_low

from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import read_json, write_json
from patientrsi.online import target
from patientrsi.protocol import ROOT, STEPS, schedule

from .acl_trajectory import read_steps


def profile(item, record):
    assert item["family"] == NULL and record["family"] == NULL
    values = record["m_a"] + record["m_b"]
    center = median_low(values)
    targets = [target(item, "a", m) for m in values]
    match = [float(m == center) for m in values]
    delta = mean(v * t for v, t in zip(match, targets, strict=True)) - mean(match) * mean(targets)
    return dict(
        family=item["base_family"],
        pole=item["pole"],
        target=mean(targets),
        agreement=mean(match),
        active=len(set(match)) > 1,
        aligned=delta > 1e-8,
        opposed=delta < -1e-8,
        constant=len(set(targets)) == 1,
    )


def summarize(rows):
    active = [r for r in rows if r["active"]]
    return dict(
        n=len(rows),
        active=len(active),
        aligned=sum(r["aligned"] for r in active),
        opposed=sum(r["opposed"] for r in active),
        target=mean(r["target"] for r in rows),
        agreement=mean(r["agreement"] for r in rows),
    )


def audit(name):
    spec = read_json(ROOT / name / "spec.json")["result"]
    _, items = schedule(spec["seed"])
    by = {i["item_id"]: i for i in items}
    batches = read_steps(ROOT / name)
    controls = defaultdict(list)
    for j, batch in enumerate(batches):
        for r in batch:
            if r["family"] == NULL:
                rec = profile(by[r["item_id"]], r)
                for key in ["total", rec["family"], f"segment-{j // 25}", rec["pole"]]:
                    controls[key].append(rec)
    stats = {k: summarize(v) for k, v in controls.items()}
    if len(batches) == STEPS:
        write_json(ROOT / "summary/controls" / (name + ".json"), stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    for name in parser.parse_args().names:
        result = audit(name)
        for group in ["total", *FAMILIES, "good", "bad"]:
            if group in result:
                info = result[group]
                print(
                    name,
                    group,
                    "n",
                    info["n"],
                    "varying",
                    info["active"],
                    "aligned",
                    info["aligned"],
                    "opposed",
                    info["opposed"],
                    "target",
                    round(info["target"], 3),
                )
