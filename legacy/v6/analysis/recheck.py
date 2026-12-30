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
SEEDS = (20261207, 20261208, 20261209)
# Split, label and stored replies of every row, in the order of the table.
ROWS = (
    ("test", "Untrained", "acl21/base"),
    *(("test", f"Vanilla GRPO, seed {i}", f"acl21/vanilla-{s}") for i, s in enumerate(SEEDS, 1)),
    *(("test", f"KL penalty, seed {i}", f"cross-4b-kl/kl05-{s}") for i, s in enumerate(SEEDS, 1)),
    *(("test", f"Sum of updates, seed {i}", f"cross-4b-sum/sum50_75-{s}") for i, s in enumerate(SEEDS, 1)),
    ("dev", "Untrained", "acl21/base"),
    *(("dev", f"Vanilla GRPO, seed {i}", f"acl21/vanilla-{s}") for i, s in enumerate(SEEDS, 1)),
    ("dev", "DPO, seed 1", f"acl21/dpo-{SEEDS[0]}"),
    ("dev", r"\Version{} 3, update 50", f"cross-4b/balanced-{SEEDS[0]}@50"),
    *(("dev", rf"\Ours{{}}, seed {i}", f"cross-4b/staged-{s}") for i, s in enumerate(SEEDS[:2], 1)),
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


def table():
    """The LaTeX table of both readers. A missing reading stays marked as pending."""
    body, last = [], None
    for split, label, full in ROWS:
        run, _, name = full.partition("/")
        if split != last:
            title = {"dev": "60 development cases", "test": "240 test cases"}[split]
            body += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
            last = split
        cells = []
        for reader in ("J14", READER):
            f = folder(run, split, name) / f"traits-{reader}-summary.json"
            s = read_json(f) if f.exists() else {}
            if reader == READER:
                # Its manner comes from one pass for all rows, the one that stored the picked manner.
                picked = f.with_name(f"voices-{reader}-plain.json")
                rows = read_json(picked)["result"] if picked.exists() else []
                s = {k: v for k, v in s.items() if k != "manner"}
                s |= dict(manner=sum(r["heard"] == r["style"] for r in rows) / len(rows)) if rows else {}
            cells += [f"${100 * s[k]:.1f}$" if k in s else r"\pending" for k in ("manner", "case")]
        body.append(" & ".join([r"\quad " + label, *cells]) + r" \\")
    pending = r" \pending{} marks readings we do not have." if any(r"\pending" in x for x in body) else ""
    lines = [
        r"\begin{table}[t]",
        r"\caption{Recognition of the same stored replies by two readers (Qwen3-4B patients, \%, chance 25\%). "
        r"gpt-oss-20b answered the two questions in separate passes." + pending + r"}\label{tab:recheck}",
        r"\centering\renewcommand{\arraystretch}{1.0}",
        r"\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{2}{c}{\textbf{Qwen3-14B}} & "
        r"\multicolumn{2}{c}{\textbf{gpt-oss-20b}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r" & Man. & Case & Man. & Case \\",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]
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
        TABLE.write_text(table())


if __name__ == "__main__":
    main()
