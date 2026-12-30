"""Frozen random audit of test episodes. No agent predictions in the draw."""

import argparse
from collections import Counter, defaultdict

from .human import ROOT
from .reading_packets import distribute, intake, sample, validate_interval

FULL = "verify-test-sources"
BASE = "03f924ceec14faa11d5f0d16cc18ea0d2e69d63df13e88316ef2c690f0654f8f"
LABEL = "verify-random"
ENDPOINT = "At least one of the two main history readings differs from the generator."


def frame(links):
    units = defaultdict(list)
    seen = set()
    assert len(links) == 7980
    for r in links:
        cat = r["condition"]
        if cat == "dialogue":
            continue
        assert cat in ("main", "paraphrase", "prose", "random")
        episode = (r["source"], r["rel"])
        key = (episode, cat, r["h"])
        assert key not in seen and r["h"] in (0, 1)
        seen.add(key)
        units[episode].append(
            dict(
                qid=r["qid"],
                category=cat,
                gold=r["answer"],
                history=r["h"],
                primary=cat == "main",
            )
        )
    assert len(units) == 960
    counts = Counter()
    for rows in units.values():
        n = Counter(z["category"] for z in rows)
        assert n["main"] == n["paraphrase"] == 2 and set(n.values()) == {2}
        counts.update(n.keys())
    assert counts == {"main": 960, "paraphrase": 960, "prose": 954, "random": 959}
    return units


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sample", "intake", "full", "answers"))
    mode = ap.parse_args().mode
    if mode in ("full", "answers"):
        distribute(ROOT, FULL if mode == "full" else "verify-test-answers")
        return
    validate_interval()
    plan = sample(ROOT, FULL, BASE, LABEL, frame, 128, 314159, ENDPOINT)
    if mode == "intake":
        intake(ROOT, LABEL, plan)


if __name__ == "__main__":
    run()
