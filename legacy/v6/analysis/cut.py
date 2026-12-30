"""Is the manner of speaking harder to hear only because replies got shorter?

For every clinician line, the untrained reply and the trained reply are cut to the shorter of their two lengths, and
Qwen3-14B answers the recognition questions about both. The two sides then have the same number of words on every
line. Very short pieces may be too little to judge by, so results are read by length, not only in total. A cut
sentence can sound unnatural. This is a control and not a measure of any policy.
"""

import argparse

from ocd_bench import sampling
from ocd_bench.store import cached, read_json
from patientrsi.evaluate import design
from patientrsi.protocol import JUDGES, K
from patientrsi.readout import audit_indices, test_pool
from patientrsi.traits import LETTERS, ask, case, folder

from .voices import question

BANDS = ((1, 7), (8, 14), (15, 24), (25, 10_000))


def audited(run, split, name, n):
    where = folder(run, split, name)
    draws = [r for f in sorted(where.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    if len(draws) != 2 * K * n:
        raise ValueError(f"Incomplete draws: {run}/{name}")
    return {(draws[i]["item_id"], draws[i]["side"]): draws[i]["text"] for i in audit_indices(draws)}


def shortened(text, words):
    """The first ``words`` words. A reply that is already as short stays whole."""
    return " ".join(text.split()[:words]) if len(text.split()) > words else text


def rows(cards, items, reference, trained):
    out = []
    for it in items:
        card = cards[it["patient_id"]]
        for side in ("a", "b"):
            key, name = (it["item_id"], side), f"{it['item_id']}:{side}"
            words = max(1, min(len(reference[key].split()), len(trained[key].split())))
            for policy, full in (("reference", reference[key]), ("trained", trained[key])):
                text = shortened(full, words)
                asked, options = question(card["style"], it[sampling.SIDES[side]], text, name, "plain")
                out.append(
                    dict(item=it["item_id"], side=side, patient=it["patient_id"], family=it["family"])
                    | dict(policy=policy, style=card["style"], words=words, whole=text == full, options=options)
                    | dict(manner=asked, case=case(card, cards, text, name))
                )
    return out


def read(workers, reference, trained, split):
    cards, items = design(split, "core")
    texts = []
    for full in (reference, trained):
        run, name = full.split("/")
        texts.append(audited(run, split, name, len(items)))
    asked = rows(cards, items, *texts)

    def compute():
        got = ask(workers, [r["manner"] for r in asked] + [r["case"][0] for r in asked], LETTERS)
        out = []
        for r, voice, who in zip(asked, got[: len(asked)], got[len(asked) :], strict=True):
            heard = r["options"][LETTERS.index(voice)]
            out.append(r | dict(heard=heard, manner=heard == r["style"], case=who == r["case"][1]))
        return out

    where = folder(run, split, name) / "cut-J14.json"
    out = cached(where, ["J14", JUDGES["judge_hi"], reference, asked], compute)
    for low, high in ((1, 10_000), *BANDS):
        part = [r for r in out if low <= r["words"] <= high]
        share = {
            f"{policy} {k}": round(100 * sum(r[k] for r in side) / max(1, len(side)), 1)
            for k in ("manner", "case")
            for policy in ("reference", "trained")
            if (side := [r for r in part if r["policy"] == policy])
        }
        print(split, trained, f"{low}-{high} words, {len(part) // 2} lines", share, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--reference", default="acl21/base")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--fraction", type=float, default=0.5)
    args = p.parse_args()
    workers = test_pool(args.gpu, args.fraction)
    try:
        for full in args.names:
            read(workers, args.reference, full, args.split)
    finally:
        workers.stop_all()


if __name__ == "__main__":
    main()
