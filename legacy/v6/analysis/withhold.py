"""Which reactions does a policy fail to learn if training protects the voice?

Two of the six practices ask the patient to say less on one side: fewer new facts after a closed question (R1) and less
disclosure after a judgment (R5). We found on development cases that the runs with a KL penalty, a listener penalty or
the identity reward lag there most, and wrote down a test for the 240 test cases before reading the KL runs on them
(docs/experiment/2026-12-28_cross.md, 29 Dec, 20:33):

    1. the mean PS on R1 and R5 lies at least twice as far below Vanilla GRPO as that on the other four,
    2. replies to a closed question are at least twice as long as after Vanilla GRPO.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.withhold dev test
"""

import argparse
from collections import defaultdict
from statistics import mean

from ocd_bench.store import read_json
from patientrsi.protocol import SEEDS

from .acl_stats import read_part
from .acl_tables import write
from .coin import PROTOCOL
from .cross import EIGHT, FOUR, OLD, RUNS
from .soup import HEARD, READ, TETHERED

LESS, OTHER = ("R1", "R5"), ("R4", "R6", "R7", "R8")
KINDS = {  # label -> name of the runs and the folders that hold them on development and on test cases
    "Untrained": ("base", {}),
    "Vanilla GRPO": ("vanilla", {}),
    "KL penalty": ("kl05", TETHERED),
    "Listener, $0.3$": ("listen03", HEARD),
    "Listener, $1$": ("listen1", HEARD),
    "Listener, $3$": ("listen3", HEARD),
    "Identity reward": ("balanced", READ),
    "Sum of updates": ("sum50_75", READ),
}
TESTED = ("KL penalty", "Identity reward")


def names(kind, split, size):
    name, moved = KINDS[kind]
    home = FOUR if size == "4B" else EIGHT
    folder = moved.get(home, home) if split == "test" else home
    if name in ("base", "vanilla") and size == "4B":
        folder = OLD
    return [f"{folder}/{name}"] if name == "base" else [f"{folder}/{name}-{s}" for s in SEEDS]


def reading(full, split):
    """PS per practice, new facts and disclosure on both sides, and the words of a reply per practice and side."""
    run, name = full.split("/")
    folder = RUNS / run / "evaluation" / split / name / "core"
    if not (folder / PROTOCOL / "complete.json").exists():
        return None
    ps, level, words = defaultdict(list), defaultdict(list), defaultdict(list)
    family = {}
    for r in read_part(split, full, "core", PROTOCOL):
        family[r["item_id"]] = r["family"]
        ps[r["family"]].append(r["ps"])
        for s in "ab":
            level[r["family"] + s] += r["m_" + s]
    for f in sorted(folder.glob("sample-*.json")):
        for x in read_json(f)["result"]["replies"]:
            words[family[x["item_id"]] + x["side"]].append(len(x["text"].split()))
    each = {f: 100 * mean(ps[f]) for f in (*LESS, *OTHER)}
    return each | dict(
        less=mean(each[f] for f in LESS), other=mean(each[f] for f in OTHER),
        facts=mean(level["R1b"]), closed=mean(words["R1b"]),
        told=100 * mean(level["R5b"]), judged=mean(words["R5b"]),
    )  # fmt: skip


def verdict(kind, vanilla):
    """Both parts of the test, from the means over seeds."""
    lag = {k: vanilla[k] - kind[k] for k in ("less", "other")}
    return dict(lag=lag, first=lag["less"] >= 2 * max(lag["other"], 0), second=kind["closed"] >= 2 * vanilla["closed"])


def average(runs):
    return {k: mean(r[k] for r in runs) for k in runs[0]}


def table(found):
    """``found`` maps the title of a block to the readings of its policies."""
    body = []
    for title, rows in found.items():
        body += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for label, runs in rows.items():
            x = average(runs)
            cells = [f"${x[k]:.{d}f}$" for k, d in COLUMNS.items()]
            body.append(f"{label} & {len(runs)} & " + " & ".join(cells) + r" \\")
    return [
        r"\begin{table}[t]",
        r"\caption{What a policy does not learn if training protects the voice. Less is the mean PS (\%) on the two "
        r"practices where the patient should say less on one side, new facts and disclosure, and Other that on the "
        r"other four. Facts and Words describe the reply to a closed question (new facts, length), and Told is how "
        r"often (\%) a patient discloses after a judgment. $n$ is the number of runs.}\label{tab:withhold}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Policy} & $n$ & Less & Other & Facts & Words & Told \\",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


COLUMNS = dict(less=1, other=1, facts=2, closed=0, told=0)
TITLES = dict(dev="60 development cases", test="240 test cases")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=TITLES)
    p.add_argument("--size", choices=("4B", "8B"), default="4B")
    args = p.parse_args()
    found = {}
    for split in args.splits:
        rows = {k: [r for n in names(k, split, args.size) if (r := reading(n, split))] for k in KINDS}
        rows = found[f"Qwen3-{args.size}, {TITLES[split]}"] = {k: v for k, v in rows.items() if v}
        for label, runs in rows.items():
            print(split, f"{label:16s}", len(runs), {k: round(v, 2) for k, v in average(runs).items()})
        for label in TESTED:
            if label in rows:
                print(split, label, verdict(average(rows[label]), average(rows["Vanilla GRPO"])))
    if args.size == "4B":
        write("withhold", table(found))


if __name__ == "__main__":
    main()
