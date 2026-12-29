"""How often does Qwen3-14B recognize the manner in the written history? A reference point for the manner scores.

The patient turns of the histories were written with the case card in view and passed the checks of the bank. They are
no human speech. The question, options and reader are those of ``voices``. A turn that several items of a patient share
is read once. ``last`` keeps only the patient turn right before the tested clinician line, one per item.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.history_voice --gpu 4 --fraction 0.42
"""

import argparse
from statistics import mean

import numpy as np

from ocd_bench.spec import NULL
from ocd_bench.store import cached
from patientrsi.evaluate import design
from patientrsi.protocol import JUDGES
from patientrsi.readout import test_pool

from .cross import RUNS
from .voices import LETTERS, STYLES, WORDINGS, ask, question


def turns(cards, items):
    """Each patient turn once, with the clinician line before it and whether it ends the history of an item."""
    out = {}
    for it in items:
        if it["family"] == NULL:
            continue
        prefix = it["prefix"]
        for i in range(1, len(prefix)):
            if prefix[i]["speaker"] == "patient":
                key = it["patient_id"], prefix[i - 1]["text"], prefix[i]["text"]
                row = out.setdefault(key, dict(style=cards[key[0]]["style"], last=0))
                row["last"] += i == len(prefix) - 1
    return [dict(patient=p, line=line, text=text) | row for (p, line, text), row in out.items()]


def accuracy(rows, weight=lambda r: 1, rounds=10000, seed=21):
    """Percent recognized, averaged over patients, with a patient bootstrap."""
    by = {}
    for r in rows:
        if weight(r):
            by.setdefault(r["patient"], []).append((r["heard"] == r["style"], weight(r)))
    each = np.array([sum(a * w for a, w in v) / sum(w for _, w in v) for v in by.values()])
    draws = each[np.random.default_rng(seed).integers(0, len(each), (rounds, len(each)))].mean(axis=1)
    return [round(100 * float(x), 1) for x in (each.mean(), *np.quantile(draws, (0.025, 0.975)))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--fraction", type=float, default=0.42)
    p.add_argument("--split", choices=("dev", "test"), nargs="+", default=["dev", "test"])
    args = p.parse_args()
    workers = test_pool(args.gpu, args.fraction)
    try:
        for split in args.split:
            cards, items = design(split, "core")
            rows = turns(cards, items)
            for wording in WORDINGS:
                asked = [
                    question(r["style"], r["line"], r["text"], f"{r['patient']}:{r['text']}", wording) for r in rows
                ]

                def compute(asked=asked):
                    return ask(workers, [q for q, _ in asked], LETTERS)

                where = RUNS / "acl21" / "summary" / split / f"history-voice-J14-{wording}.json"
                got = cached(where, [JUDGES, wording, asked], compute)
                read = [
                    r | dict(heard=o[LETTERS.index(g)] if g in LETTERS else None)
                    for r, (_, o), g in zip(rows, asked, got, strict=True)
                ]
                by = {s: accuracy([r for r in read if r["style"] == s])[0] for s in STYLES}
                words = mean(len(r["text"].split()) for r in read)
                print(
                    split, wording, len(read), "turns", accuracy(read), "last", accuracy(read, lambda r: r["last"]), by
                )
                print("  mean words", round(words, 1), flush=True)
    finally:
        workers.stop_all()


if __name__ == "__main__":
    main()
