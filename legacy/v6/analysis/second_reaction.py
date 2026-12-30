"""Does DA hold when gpt-oss-20b instead of Qwen3-14B reads the reactions?

The questions and the explain-first setting are those of the Qwen3-8B training reader (configs/eight.yaml), which were
fixed on hand-checked replies before any run. gpt-oss-20b gave the training reward of the 8B policies but none of the
4B ones, so this check is independent for 4B only. Replies are the stored ones.

    PATIENT_CONFIG=eight.yaml $OCD_PY -m analysis.second_reaction acl21/base acl21/vanilla-20261207 --gpu 6
"""

import argparse
from pathlib import Path
from statistics import mean

from ocd_bench import sampling
from ocd_bench.inference.client import Workers
from ocd_bench.spec import NULL
from ocd_bench.store import cached, read_json, write_json
from patientrsi.evaluate import design
from patientrsi.judge import PLAN, annotate
from patientrsi.protocol import CONFIG, JUDGES, ROOT, K
from patientrsi.traits import folder

from .acl_stats import patients

STRIDE = 60  # contrasts per stored shard


def read(workers, run, name, split="dev"):
    where = folder(run, split, name)
    replies = [r for f in sorted(where.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    cards, bank = design(split, "core")
    if [it["item_id"] for it in bank for _ in range(2 * K)] != [r["item_id"] for r in replies]:
        raise ValueError(f"Incomplete draws: {run}/{name}")
    records = []
    for start in range(0, len(bank), STRIDE):
        items, part = bank[start : start + STRIDE], replies[2 * K * start : 2 * K * (start + STRIDE)]

        def compute(items=items, part=part):
            answers = annotate(cards, items, part, workers=workers, fidelity=False)
            return sampling.records(items, cards, part, answers)

        records += cached(where / "reactions-O20" / f"{start:04}.json", [JUDGES["judge"], PLAN, items, part], compute)
    by = patients([r for r in records if r["family"] != NULL])
    out = dict(DA=mean(by.values()), per_patient=by)
    write_json(where / "reactions-O20-summary.json", out)
    print(split, run, name, "O20 DA", round(100 * out["DA"], 1), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--fraction", type=float, default=0.5)
    args = p.parse_args()
    if "gpt-oss-20b" not in str(JUDGES["judge"]):
        raise SystemExit("Run the second reader with PATIENT_CONFIG=eight.yaml")
    setting = CONFIG | {"workers": {"judge": [dict(gpu=args.gpu, fraction=args.fraction)]}}
    workers = Workers(setting, Path(ROOT) / f"reactions-{args.gpu}")
    try:
        for full in args.names:
            run, _, name = full.partition("/")
            read(workers, run, name, args.split)
    finally:
        workers.stop_all()


if __name__ == "__main__":
    main()
