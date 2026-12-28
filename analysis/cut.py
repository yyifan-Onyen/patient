"""Is recognition lower only because replies got shorter?

Every audited reply of the untrained patient is cut to the number of words of the trained policy's reply to the same
clinician line, and Qwen3-14B answers the two recognition questions again. If length were the whole reason, the cut
replies would be recognized as rarely as the trained ones. A cut sentence can sound unnatural, and the longer reply
may have opened with less telling words, so this is a control and not a measure of any policy.
"""

import argparse

from ocd_bench import sampling
from ocd_bench.store import cached, read_json
from patientrsi.evaluate import design
from patientrsi.protocol import JUDGES, K
from patientrsi.readout import audit_indices, test_pool
from patientrsi.traits import LETTERS, ask, case, folder, manner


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
            key = it["item_id"], side
            words = len(trained[key].split())
            text = shortened(reference[key], max(words, 1))
            name = f"{it['item_id']}:{side}"
            out.append(
                dict(item=it["item_id"], side=side, patient=it["patient_id"], family=it["family"], style=card["style"])
                | dict(words=len(text.split()), target=words, whole=text == reference[key])
                | dict(manner=manner(card, it[sampling.SIDES[side]], text, name), case=case(card, cards, text, name))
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
        got = ask(workers, [r[k][0] for k in ("manner", "case") for r in asked], LETTERS)
        n = len(asked)
        return [r | dict(manner=got[i] == r["manner"][1], case=got[n + i] == r["case"][1]) for i, r in enumerate(asked)]

    out = cached(folder(run, split, name) / "cut-J14.json", ["J14", JUDGES["judge_hi"], reference, asked], compute)
    share = {k: round(100 * sum(r[k] for r in out) / len(out), 1) for k in ("manner", "case", "whole")}
    print(split, reference, "cut to", trained, share, flush=True)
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
