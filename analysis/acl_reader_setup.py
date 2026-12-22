"""Tune protocol on constructed cases, then run a held-out reader audit without task-model results."""

import argparse
import time
from collections import defaultdict

from ocd_bench.store import write_json
from patientrsi.judge import audit
from patientrsi.protocol import JUDGES, ROOT
from patientrsi.readout import read_test, test_pool

from .validate_readers import calibration, metrics


def run(workers, split, versions):
    cards, items, cases, replies = calibration(split)
    by = {it["item_id"]: it for it in items}
    f = defaultdict(dict)
    audit(cards, by, replies, f, workers, "judge_hi")
    for version in versions:
        t = time.monotonic()
        answers = read_test(workers, cards, items, replies, version)
        for i, r in f.items():
            answers[i].update(r)
        stats = metrics(cases, items, answers)
        print(
            split,
            version,
            round(time.monotonic() - t, 2),
            {k: (round(v["precision"], 3), round(v["recall"], 3)) for k, v in stats.items()},
            flush=True,
        )
        write_json(ROOT / "audit" / f"J14-{version}-{split}.json", dict(answers=answers, stats=stats))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("versions", nargs="+")
    p.add_argument("--split", choices=["heldout", "tune"], default="tune")
    p.add_argument("--gpu", type=int, default=5)
    p.add_argument("--fraction", type=float, default=0.51)
    p.add_argument("--retain", action="store_true")
    args = p.parse_args()
    workers = test_pool(args.gpu, args.fraction)
    try:
        workers.ensure("judge_hi", JUDGES["judge_hi"])
        run(workers, args.split, args.versions)
    finally:
        if not args.retain:
            workers.stop_all()


if __name__ == "__main__":
    main()
