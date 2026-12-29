"""How much of the copying across patients is a matter of reply length, and what the training signal does to length.

Everything is computed from stored replies. The first part uses the persona design of ``acl_interchange``: the same
case, history and clinician line under each of four manners. The second part uses the training replies.
"""

import argparse
from collections import defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from ocd_bench.spec import NULL
from ocd_bench.store import read_json
from patientrsi.online import credit
from patientrsi.protocol import SEEDS, K, schedule

from .acl_interchange import blocks
from .acl_stats import locate
from .acl_style import STYLES
from .acl_tables import write

BINS = ((1, 7), (8, 14), (15, 24), (25, 10_000))
LONG = 20
VANILLA = [f"vanilla-{s}" for s in SEEDS]
# Every version of the method and the seeds it has training samples for.
VERSIONS = (
    ("1", "cross-8b/cross-20261207"),
    ("2", "cross-8b/ranked-20261207"),
    ("3", "cross-4b/balanced-20261207"),
    ("4", "cross-4b/matched-20261207"),
    ("5", "cross-4b/gated-20261207"),
    ("6", "cross-4b/gated_own-20261207"),
    ("7", "cross-4b/staged-20261207"),
    ("7", "cross-4b/staged-20261208"),
)


def lines(name):
    """One row per clinician line: patient, mean words, identical pairs within and between manners."""
    out = {}
    for (item, side), by in blocks(name).items():
        texts = [by[s] for s in STYLES]
        within = float(np.mean([a == b for t in texts for a, b in combinations(t, 2)]))
        between = float(np.mean([a == b for t, u in combinations(texts, 2) for a in t for b in u]))
        words = mean(len(x.split()) for t in texts for x in t)
        out[item, side] = ("-".join(item.split("-")[:2]), words, within, between)
    return out


def pairs(rows):
    """Percent of identical pairs within and between manners, and their ratio. Patients count equally."""
    per = defaultdict(list)
    for patient, _, within, between in rows:
        per[patient].append((within, between))
    a, b = np.mean([np.mean(v, axis=0) for v in per.values()], axis=0)
    return dict(same=100 * a, other=100 * b, ratio=b / a if a else None, lines=len(list(rows)), patients=len(per))


def draws(name, first=0, last=10_000):
    root, policy = locate(name)
    files = sorted((root / policy / "draws").glob("*.json"))
    return {int(f.stem): read_json(f) for f in files if first <= int(f.stem) < last}


def patient(reply):
    return "-".join(reply["item_id"].split("-")[:2])


def copied(steps):
    """Token count and whether another patient said the same words, for every reply in these updates."""
    who, rows = defaultdict(set), []
    for x in steps.values():
        for r in x["replies"]:
            text = r["text"].strip()
            who[text].add(patient(r))
            rows.append((r["tokens"], text))
    return [(n, len(who[t]) > 1) for n, t in rows]


def by_length(rows):
    out = {}
    for low, high in BINS:
        part = [c for n, c in rows if low <= n <= high]
        out[low] = dict(share=100 * mean(part) if part else None, n=len(part))
    return out


def groups(name, first=0, last=10_000):
    """(contrast item, behavior rewards, credited values, tokens) for both lines of every item."""
    seed = int(name.rsplit("-", 1)[1])
    items = {it["item_id"]: it for it in schedule(seed)[1]}
    for x in draws(name, first, last).values():
        for r in x["records"]:
            it = items[r["item_id"]]
            idx = r["replies_a"] + r["replies_b"]
            plain = credit("vanilla", it, r, x["replies"])
            yield it["family"] != NULL, plain, [x["reward"][i] for i in idx], [x["replies"][i]["tokens"] for i in idx]


def counterpart(name, first=0, last=10_000):
    """Of the fully correct groups on contrast items, the share whose other line is not fully correct."""
    alone = total = 0
    for contrast, b, _, _ in groups(name, first, last):
        if contrast:
            full = [min(b[:K]) == 1, min(b[K:]) == 1]
            total += sum(full)
            alone += sum(full) == 1
    return alone, total


def length_gap(name, first=0, last=10_000):
    """Mean tokens of replies above their group's mean minus those below it, averaged over groups."""
    gaps = dict(behavior=[], identity=[])
    for _, b, credited, tokens in groups(name, first, last):
        for i in range(0, 2 * K, K):
            r, n = credited[i : i + K], tokens[i : i + K]
            center = mean(r)
            up = [t for v, t in zip(r, n, strict=True) if v > center + 1e-9]
            down = [t for v, t in zip(r, n, strict=True) if v < center - 1e-9]
            if up and down:
                gaps["behavior" if len(set(b[i : i + K])) > 1 else "identity"].append(mean(up) - mean(down))
    return {k: (mean(v) if v else None, len(v)) for k, v in gaps.items()}


def average(names, keep=lambda row: True):
    """Seed-averaged words and identical pairs over the lines that pass ``keep``."""
    rows = [[r for r in lines(n).values() if keep(r)] for n in names]
    out = [pairs(r) | dict(words=mean(x[1] for x in r)) for r in rows]
    mid = {k: mean(x[k] for x in out) for k in ("same", "other", "words", "lines")}
    return mid | dict(ratio=mid["other"] / mid["same"])


def shared_lines(name, base="base"):
    """Identical pairs of both policies on the lines where both average at least LONG words."""
    one, two = lines(name), lines(base)
    keep = [k for k in one if min(one[k][1], two[k][1]) >= LONG]
    return pairs([one[k] for k in keep]), pairs([two[k] for k in keep])


def length_table():
    seeds = {n: [f"{n}-{s}" for s in SEEDS] for n in ("sft", "dpo", "vanilla", "anchor")}
    rows = [("Untrained", ["base"]), ("SFT", seeds["sft"]), ("DPO", seeds["dpo"])]
    for label, method in (("Vanilla", "vanilla"), ("Paired", "anchor")):
        rows += [(f"{label}, {i}", [n]) for i, n in enumerate(seeds[method], 1)]
    out = []
    for label, names in rows:
        a, b = average(names), average(names, lambda r: r[1] >= LONG)
        cells = [f"{a['words']:.1f}", *(f"{a[k]:.1f}" for k in ("same", "other")), f"{a['ratio']:.2f}"]
        cells += [f"{b['lines']:.0f}", *(f"{b[k]:.1f}" for k in ("same", "other")), f"{b['ratio']:.2f}"]
        print(label, cells)
        out.append(" & ".join([label, *(f"${c}$" for c in cells)]) + r" \\")
    write(
        "length",
        [
            r"\begin{table}[t]",
            r"\caption{Identical pairs of replies (\%) and reply length, for 4B patients in the design of "
            r"Table~\ref{tab:interchange}. The right half keeps clinician lines on which the policy averages at least "
            + str(LONG)
            + r" words. SFT and DPO are averaged over three seeds. The other rows give each seed.}\label{tab:length}",
            r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
            r"\toprule",
            r" & \multicolumn{4}{c}{\textbf{All 288 lines}} & \multicolumn{4}{c}{\textbf{Long replies}} \\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
            r" & Words & Same & Other & Ratio & Lines & Same & Other & Ratio \\",
            r"\midrule",
            *out,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ],
    )


def signal_table():
    rows = [(r"Vanilla GRPO, 4B", VANILLA), (r"Vanilla GRPO, 8B", [f"cross-8b/vanilla-{s}" for s in SEEDS])]
    rows += [(f"{v} ({'8B' if '8b' in n else '4B'})", [n]) for v, n in VERSIONS[:-2]]
    rows += [(f"{v} (4B), seed {i}", [n]) for i, (v, n) in enumerate(VERSIONS[-2:], 1)]
    out = []
    for label, names in rows:
        size = [len(draws(n)) for n in names]
        # The last version starts at update 76. Its rows wait for the whole run.
        if "staged" in names[0] and size[0] < 50:
            print(label, "pending", size)
            out.append(" & ".join([label, *[r"\pending"] * 5]) + r" \\")
            continue
        alone, total = map(sum, zip(*map(counterpart, names), strict=True))
        gaps = [length_gap(n) for n in names]
        cells = [f"${total:,}$".replace(",", "{,}"), f"${100 * alone / total:.0f}$"]
        for kind in ("behavior", "identity"):
            n = sum(g[kind][1] for g in gaps)
            gap = sum(g[kind][0] * g[kind][1] for g in gaps if g[kind][1]) / n if n else None
            cells.append("--" if gap is None else f"${gap:+.1f}$")
        cells.append(f"${gaps[0]['identity'][1]:,}$".replace(",", "{,}") if gaps[0]["identity"][1] else "--")
        print(label, cells)
        out.append(" & ".join([label, *cells]) + r" \\")
    write(
        "groups",
        [
            r"\begin{table}[t]",
            r"\caption{Training groups by \version{}. Of the 12{,}000 prompt groups of Vanilla GRPO at each size, 49\% "
            r"at 4B and 46\% at 8B are fully correct. Groups counts the fully correct groups on contrast lines, for "
            r"Vanilla GRPO over three seeds. Alone is the share of fully correct contrast "
            r"groups (\%) whose other line had a reply that was not fully correct. The length columns give the "
            r"mean tokens of replies above the average advantage of their group minus those below it, in groups "
            r"ordered by behavior and by identity. They describe what was favored and do not show a "
            r"cause.}\label{tab:groups}",
            r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}",
            r"\toprule",
            r" & \multicolumn{2}{c}{\textbf{Fully correct}} & \multicolumn{2}{c}{\textbf{Length}} & "
            r"\textbf{Identity} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"\Version{} & Groups & Alone & Beh. & Id. & groups \\",
            r"\midrule",
            *out,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ],
    )


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    length_table()
    for name in VANILLA:
        print(name, "and the untrained patient on shared long lines", *shared_lines(name))
    # Another patient must say the same words within the same five updates.
    pooled = [r for n in VANILLA for a in range(40, 85, 5) for r in copied(draws(n, a, a + 5))]
    print("Updates 41 to 85, copied by another patient, by tokens", by_length(pooled))
    for name in VANILLA:
        spans = ((40, 60), (65, 85))
        print(name, [round(mean(n for n, _ in copied(draws(name, *s))), 1) for s in spans], "tokens")
        print(
            "   other line not correct",
            [round(100 * a / n) for a, n in (counterpart(name, i, i + 25) for i in range(0, 125, 25))],
        )
    signal_table()


if __name__ == "__main__":
    main()
