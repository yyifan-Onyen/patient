"""Can a model serve as judge? Precision and recall on constructed replies whose labels are known (GOAL 4.4)."""

import time
from collections import defaultdict

from ocd_bench import bench, readtest
from ocd_bench.checks import precision_recall
from ocd_bench.store import read_json, write_json

from .judge import Judge
from .protocol import CONFIG, RUN, RUNS

SETS = {"A": "cases-tune", "B": "cases-heldout"}  # A chooses how a judge is asked, B only checks the choice


def validate(name, gpu, fraction):
    cards, bank = bench.load(dict(CONFIG, bench={"version": "v1"}), "dev")
    by, table = {it["item_id"]: it for it in bank}, {}
    with Judge(name, gpu, fraction) as judge:
        for label, file in SETS.items():
            cases = read_json(f"{CONFIG['paths']['data']}/readtest/v1/{file}.json")
            replies = [dict(item_id=c["item_id"], side=c["side"], k=0, text=c["reply"], finish="stop") for c in cases]
            start, found = time.monotonic(), defaultdict(list)
            answers = judge.behavior(cards, bank, replies)
            for i, verdict in judge.check(cards, bank, replies).items():
                answers[i]["fidelity"] = verdict
            for i, c in enumerate(cases):
                for kind, outcomes in readtest.binary_outcomes(c, by[c["item_id"]], answers[i]).items():
                    found[kind] += outcomes
            table[label] = {k: precision_recall(*map(list, zip(*v, strict=True))) for k, v in found.items()}
            text = " ".join(f"{k} {v['precision']:.2f}/{v['recall']:.2f}" for k, v in table[label].items())
            print(name, label, f"{time.monotonic() - start:.0f}s", text, flush=True)
    write_json(RUNS / RUN / "judges" / f"{name}.json", dict(plan=judge.plan, sets=table))
