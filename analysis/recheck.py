"""Ask gpt-oss-20b the two recognition questions about replies Qwen3-14B has already read.

The training score and the main reader are both Qwen3 models, and one setting of the score was chosen against that
reader. This reading comes from another model family. It uses the same stored replies, questions and option order,
explains before it answers, and changes no main result. Run it with PATIENT_CONFIG=eight.yaml.
"""

import argparse
from pathlib import Path

from ocd_bench import readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.store import cached, read_json, write_json
from patientrsi.evaluate import design
from patientrsi.judge import explained
from patientrsi.protocol import CONFIG, JUDGES, ROOT, K
from patientrsi.readout import audit_indices
from patientrsi.traits import LETTERS, case, folder, manner

READER = "O20"
ROWS = (
    (r"Vanilla GRPO, 4B", "acl21/vanilla-20261207"),
    (r"\Ours{}, 4B", "cross-4b/ranked-20261207"),
    (r"Vanilla GRPO, 8B", "cross-8b/vanilla-20261207"),
    (r"\Ours{}, 8B", "cross-8b/ranked-20261207"),
)
TABLE = Path(__file__).parents[1] / "docs/paper/tables/recheck.tex"


def questions(draws, cards, items):
    """The audited replies with both questions, in the wording and option order of the main reading."""
    by = {it["item_id"]: it for it in items}
    rows = []
    for i in sorted(audit_indices(draws)):
        r = draws[i]
        it = by[r["item_id"]]
        card, key = cards[it["patient_id"]], f"{r['item_id']}:{r['side']}"
        rows.append(
            dict(
                item=r["item_id"],
                side=r["side"],
                patient=it["patient_id"],
                family=it["family"],
                manner=manner(card, it[sampling.SIDES[r["side"]]], r["text"], key),
                case=case(card, cards, r["text"], key),
            )
        )
    return rows


def read(workers, run, split, name):
    where = folder(run, split, name)
    draws = [r for f in sorted(where.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    cards, items = design(split, "core")
    if len(draws) != 2 * K * len(items):
        raise ValueError(f"Incomplete draws: {run}/{name}")
    rows = questions(draws, cards, items)

    def compute():
        ask = [
            dict(messages=readings._messages(readings.explain_first(r[kind][0], list(LETTERS)), True), seed=0)
            for kind in ("manner", "case")
            for r in rows
        ]
        got = explained(workers, "judge", ask, LETTERS)
        n = len(rows)
        return [r | dict(manner=got[i] == r["manner"][1], case=got[n + i] == r["case"][1]) for i, r in enumerate(rows)]

    out = cached(where / f"traits-{READER}.json", [READER, JUDGES["judge"], rows], compute)
    stats = {k: sum(r[k] for r in out) / len(out) for k in ("manner", "case")}
    main = where / "traits-J14.json"
    if main.exists():
        seen = {(r["item"], r["side"]): r for r in read_json(main)["result"]}
        for k in ("manner", "case"):
            stats[k + "_agreement"] = sum(r[k] == seen[r["item"], r["side"]][k] for r in out) / len(out)
    write_json(where / f"traits-{READER}-summary.json", stats | dict(n=len(out)))
    print(split, run, name, {k: round(100 * v, 1) for k, v in stats.items()}, flush=True)


def fill(text, split="test"):
    """Replace the four result rows of the table. A missing reading stays marked as pending."""
    lines = text.splitlines()
    for label, full in ROWS:
        run, _, name = full.partition("/")
        cells = []
        for reader in ("J14", READER):
            f = folder(run, split, name) / f"traits-{reader}-summary.json"
            s = read_json(f) if f.exists() else None
            cells += [rf"{100 * s[k]:.1f}" if s else r"\pending" for k in ("manner", "case")]
        at = [i for i, x in enumerate(lines) if x.startswith(label + " &")]
        if len(at) != 1:
            raise ValueError(f"Unexpected table layout: {label}")
        lines[at[0]] = " & ".join([label, *cells]) + r" \\"
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--gpu", type=int)
    p.add_argument("--fraction", type=float, default=0.5)
    p.add_argument("--table", action="store_true")
    args = p.parse_args()
    if args.names:
        if "gpt-oss-20b" not in str(JUDGES["judge"]):
            raise ValueError("Use PATIENT_CONFIG=eight.yaml")
        workers = Workers(
            CONFIG | {"workers": {"judge": [dict(gpu=args.gpu, fraction=args.fraction)]}}, ROOT / f"recheck-{args.gpu}"
        )
        try:
            for full in args.names:
                run, _, name = full.partition("/")
                read(workers, run, args.split, name)
        finally:
            workers.stop_all()
    if args.table:
        TABLE.write_text(fill(TABLE.read_text()))


if __name__ == "__main__":
    main()
