"""How often does a reply stay the same when only the manner of speaking changes?

The persona design holds the case, history and clinician line fixed and assigns each of four manners in turn. We
compare two draws under one manner with two draws under different manners. All pairs of draws count, so matched
sampling seeds have no special role.
"""

from itertools import combinations

import numpy as np

from ocd_bench.store import read_json
from patientrsi.evaluate import path
from patientrsi.protocol import SEEDS, K

from .acl_style import STYLES, analyze
from .acl_tables import NAMES, write

METHODS = ("base", "sft", "dpo", "vanilla", "anchor")


def blocks(name, split="dev"):
    """Texts indexed by (patient, item and side), manner and draw."""
    folder = path(split, name, "persona")
    replies = [r for p in sorted(folder.glob("sample-*.json")) for r in read_json(p)["result"]["replies"]]
    if not replies or len(replies) != read_json(folder / "generated.json")["n"]:
        raise ValueError(f"Missing draws for {name}")
    out = {}
    for r in replies:
        item, style = r["item_id"].rsplit("_", 1)
        out.setdefault((item, r["side"]), {}).setdefault(style, []).append(r["text"].strip())
    if any(set(v) != set(STYLES) or any(len(x) != K for x in v.values()) for v in out.values()):
        raise ValueError("Every line needs all four manners")
    return out


def rates(name):
    """Per-patient share of identical pairs of draws, within and between manners."""
    per = {}
    for (item, _), by in blocks(name).items():
        texts = [by[s] for s in STYLES]
        within = np.mean([a == b for t in texts for a, b in combinations(t, 2)])
        between = np.mean([a == b for t, u in combinations(texts, 2) for a in t for b in u])
        per.setdefault("-".join(item.split("-")[:2]), []).append((within, between))
    return np.array([np.mean(per[p], axis=0) for p in sorted(per)])


def main():
    rows = []
    rng = np.random.default_rng(20261228)
    for method in METHODS:
        names = [method] if method == "base" else [f"{method}-{s}" for s in SEEDS]
        data = np.array([rates(n) for n in names])
        style = np.mean([analyze("dev", n)["accuracy"] for n in names])
        within, between = data.mean(axis=(0, 1))
        cases = data.mean(axis=0)
        draws = cases[rng.integers(len(cases), size=(10_000, len(cases)))].mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5], axis=0) * 100
        print(
            method,
            f"same {within * 100:.1f} [{low[0]:.1f}, {high[0]:.1f}]",
            f"other {between * 100:.1f} [{low[1]:.1f}, {high[1]:.1f}]",
            "by seed",
            np.round(data.mean(axis=1) * 100, 1).tolist(),
        )
        label = r"\Paired{}" if method == "anchor" else NAMES[method]
        cells = [f"${within * 100:.1f}$", f"${between * 100:.1f}$", f"${between / within:.2f}$", f"${style * 100:.1f}$"]
        rows.append(" & ".join([label, *cells]) + r" \\")
    rows.insert(1, r"\midrule")
    rows.append(r"\Ours{} & \pending & \pending & \pending & \pending \\")
    write(
        "interchange",
        [
            r"\begin{table}[t]",
            r"\caption{Are replies tied to a speaker? Share of identical pairs of replies (\%) when both draws use "
            r"the same assigned manner and when only the manner differs, and the ratio of the two. Manner recall "
            r"classifies sets of eight replies from surface features (chance 25\%). We use 24 development cases and "
            r"average trained models over three seeds.}\label{tab:interchange}",
            r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
            r"\toprule",
            r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c}{\textbf{Identical replies}} & "
            r"\multirow{2}{*}{\shortstack{\textbf{Manner}\\\textbf{recall}$\uparrow$}} \\",
            r"\cmidrule(lr){2-4}",
            r" & Same & Other & Ratio$\downarrow$ & \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ],
    )


if __name__ == "__main__":
    main()
