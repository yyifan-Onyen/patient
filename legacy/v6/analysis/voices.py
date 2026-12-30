"""Which of the four manners of speaking does a reader hear in each reply?

``traits`` and ``recheck`` record only whether the assigned manner was recognized. This reading keeps the choice, so we
can tell a reply that sounds like another manner from one that sounds like none. ``plain`` uses the descriptions the
patients were given. ``reworded`` describes the same manners in other words, so that a patient who recites its own
description gains nothing. Replies, option order and readers are those of the main reading.
"""

import argparse
from pathlib import Path

from ocd_bench import readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import exchange
from ocd_bench.store import cached, read_json
from patientrsi.evaluate import design
from patientrsi.judge import explained
from patientrsi.protocol import CONFIG, JUDGES, ROOT, K
from patientrsi.readout import audit_indices, test_pool
from patientrsi.traits import LETTERS, STYLES, ask, folder, shuffled

REWORDED = dict(
    direct="Speaks in matter-of-fact statements and stops once the question is covered.",
    reserved="Holds back, gives little away and has to be drawn out.",
    irritable="Comes across as short-tempered and on edge, and sometimes snaps back at the clinician.",
    pleasing="Seeks the clinician's approval, goes along with suggestions and makes light of difficulties.",
)
WORDINGS = dict(plain=STYLES, reworded=REWORDED)


def question(style, line, text, key, wording):
    """The main reader's question. Returns it with the manner behind each letter."""
    options, _ = shuffled([style, *(s for s in STYLES if s != style)], key + ":manner")
    listing = "\n".join(f"{a}. {WORDINGS[wording][s]}" for a, s in zip(LETTERS, options, strict=True))
    q = (
        f"Four ways a patient may talk in therapy:\n{listing}\n\n{exchange(line, text)}\n\n"
        "Which description fits the way this patient talks best? Answer A, B, C or D."
    )
    return q, options


def heard(reader, workers, questions):
    if reader == "J14":
        return ask(workers, questions, LETTERS)
    rows = [
        dict(messages=readings._messages(readings.explain_first(q, list(LETTERS)), True), seed=0) for q in questions
    ]
    return explained(workers, "judge", rows, LETTERS)


def read(reader, workers, run, split, name, wording):
    where = folder(run, split, name)
    draws = [r for f in sorted(where.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    cards, items = design(split, "core")
    if len(draws) != 2 * K * len(items):
        raise ValueError(f"Incomplete draws: {run}/{name}")
    by, rows, asked = {it["item_id"]: it for it in items}, [], []
    for i in sorted(audit_indices(draws)):
        r = draws[i]
        it = by[r["item_id"]]
        style = cards[it["patient_id"]]["style"]
        line = it[sampling.SIDES[r["side"]]]
        asked.append(question(style, line, r["text"], f"{r['item_id']}:{r['side']}", wording))
        rows.append(
            dict(item=r["item_id"], side=r["side"], patient=it["patient_id"], family=it["family"], style=style)
            | dict(words=len(r["text"].split()))
        )

    def compute():
        got = heard(reader, workers, [q for q, _ in asked])
        return [
            r | dict(heard=options[LETTERS.index(g)] if g in LETTERS else None)
            for r, (_, options), g in zip(rows, asked, got, strict=True)
        ]

    out = cached(where / f"voices-{reader}-{wording}.json", [reader, JUDGES, wording, asked], compute)
    print(split, run, name, reader, wording, {k: round(v, 1) for k, v in recognized(out).items()}, flush=True)
    return out


def recognized(rows):
    """Percent of replies whose assigned manner is heard, by manner."""
    return {
        s: 100 * sum(r["heard"] == s for r in part) / len(part)
        for s in STYLES
        if (part := [r for r in rows if r["style"] == s])
    }


def confusion(rows):
    """Percent of replies of each assigned manner (rows) heard as each manner (columns)."""
    out = {}
    for s in STYLES:
        part = [r for r in rows if r["style"] == s]
        if not part:
            continue
        out[s] = {h: 100 * sum(r["heard"] == h for r in part) / len(part) for h in STYLES}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--reader", choices=["J14", "O20"], required=True, help="O20 needs PATIENT_CONFIG=eight.yaml")
    p.add_argument("--wording", nargs="+", choices=list(WORDINGS), default=list(WORDINGS))
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--fraction", type=float, default=0.5)
    args = p.parse_args()
    if args.reader == "O20":
        if "gpt-oss-20b" not in str(JUDGES["judge"]):
            raise SystemExit("Run the second reader with PATIENT_CONFIG=eight.yaml")
        setting = CONFIG | {"workers": {"judge": [dict(gpu=args.gpu, fraction=args.fraction)]}}
        workers = Workers(setting, Path(ROOT) / f"voices-{args.gpu}")
    else:
        workers = test_pool(args.gpu, args.fraction)
    try:
        for wording in args.wording:
            for full in args.names:
                run, _, name = full.partition("/")
                read(args.reader, workers, run, args.split, name, wording)
    finally:
        workers.stop_all()


if __name__ == "__main__":
    main()
