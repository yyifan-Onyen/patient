"""Re-read matched draws under the original multi-question case consistency protocol."""

import argparse
import random
import time
from collections import Counter

from ocd_bench import readings, sampling
from ocd_bench.spec import FAMILIES
from ocd_bench.store import write_json
from patientrsi.evaluate import check_policy, design, path
from patientrsi.protocol import CONFIG, JUDGES, K
from patientrsi.readout import test_pool

from .acl_stats import read_part


def select(cards):
    # Each case contributes three distinct families and one branch per family.
    # Within each block of four patient ids all twelve family/branch cells occur once.
    ids = sorted(cards)
    if len(ids) % 4:
        raise ValueError("Unbalanced audit")
    rng = random.Random(21430)
    rng.shuffle(ids)
    assigned = set()
    for start in range(0, len(ids), 4):
        order = rng.sample(FAMILIES, len(FAMILIES))
        choices = [rng.choice("ab") for _ in order]
        for i in range(12):
            s = choices[i % 6]
            if i >= 6:
                s = "a" if s == "b" else "b"
            assigned.add((ids[start + i // 3], order[i % 6], s))
    assert len(assigned) == 3 * len(ids)
    assert len(set(Counter((f, s) for _, f, s in assigned).values())) == 1
    return assigned


def check(workers, folder, cards, items, replies):
    groups = sampling.reading_rows(
        {r["item_id"]: r for r in items}, cards, replies, dict(fidelity=dict(question="vote", role="judge_hi"))
    )
    rows = [r for r in groups if r["key"].startswith("fidelity:")]
    labels = sampling.read(workers, JUDGES, rows, CONFIG["decoding"]["judge"], folder / "questions", 384)
    answers = sampling.answers_by_reply(rows, labels)
    unparsed = sum(v == "UNPARSED" for v in labels)
    return [readings.valid(r) and readings.faithful(answers.get(i)) for i, r in enumerate(replies)], unparsed


def audit(workers, name, split):
    check_policy(split, name)
    start = time.time()
    folder = path(split, name, "core") / "vote"
    cards, items = design(split, "core")
    selected = select(cards)
    replies = []
    quick = []
    for rec in read_part(split, name, "core", "J14-standard-sample"):
        for i, ok in zip(rec["audited"], rec["faithful"], strict=True):
            s = "a" if i < K else "b"
            if (rec["patient_id"], rec["family"], s) not in selected:
                continue
            replies.append(
                dict(item_id=rec["item_id"], side=s, k=i % K, text=rec["draws"][i], finish=rec["finishes"][i])
            )
            quick.append(ok)
    if len(replies) != len(selected):
        raise ValueError("Unexpected primary audit size")
    flags, unparsed = check(workers, folder, cards, items, replies)
    out = dict(
        n=len(flags),
        F=1 - sum(flags) / len(flags),
        quick=1 - sum(quick) / len(quick),
        agree=sum(a == b for a, b in zip(flags, quick, strict=True)) / len(flags),
        unparsed=unparsed,
        seconds=time.time() - start,
    )
    print(name, out, flush=True)
    write_json(
        folder / "summary.json",
        out | dict(flags=flags, single=quick, draws=[[r["item_id"], r["side"], r["k"]] for r in replies]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--gpu", type=int, default=5)
    p.add_argument("--fraction", type=float, default=0.51)
    p.add_argument("--retain", action="store_true")
    args = p.parse_args()
    workers = test_pool(args.gpu, args.fraction)
    try:
        for name in args.names:
            audit(workers, name, args.split)
    finally:
        if not args.retain:
            workers.stop_all()


if __name__ == "__main__":
    main()
