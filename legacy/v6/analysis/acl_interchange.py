"""How often does a reply stay the same when only the manner of speaking changes?

The persona design holds the case, history and clinician line fixed and assigns each of four manners in turn. We
compare two draws under one manner with two draws under different manners. All pairs of draws count, so matched
sampling seeds have no special role.
"""

from itertools import combinations

import numpy as np

from ocd_bench.store import read_json
from patientrsi.evaluate import design, prompts
from patientrsi.protocol import SEEDS, K

from .acl_stats import evaluation
from .acl_style import STYLES
from .acl_tables import NAMES, OURS, write
from .cross import FOUR, RUNS

# Saved replies of each row. "run/method" lies outside the 12-21 run. q8 is the untrained 8B patient of that run.
GROUPS = {
    "Qwen3-4B": [
        ("base", "Untrained"),
        ("sft", "SFT"),
        ("dpo", "DPO"),
        ("vanilla", "Vanilla GRPO"),
        ("anchor", NAMES["anchor"]),
        (OURS, NAMES[OURS]),
        ("cross-4b/balanced", "Intervention 3"),
        ("cross-4b/sum50_75", "Sum of two updates"),
    ],
    "Qwen3-8B": [
        ("q8", "Untrained"),
        ("cross-8b/vanilla", "Vanilla GRPO"),
        ("cross-8b/staged", NAMES[OURS]),
    ],
}


def later(name):
    """Replies of a policy of cross-4b to the same design. ``analysis.unseen`` sampled them with the same seeds."""
    run, _, policy = name.rpartition("/")
    return RUNS / run / "unseen" / f"{policy}-trained.json"


def draws(name, split):
    if name.startswith(f"{FOUR}/"):
        cards, bank = design("dev", "persona")
        texts = read_json(later(name))["result"]
        return [dict(r, text=t) for r, t in zip(prompts(cards, bank, "base", "persona"), texts, strict=True)]
    folder = evaluation(split, name, "persona")
    replies = [r for p in sorted(folder.glob("sample-*.json")) for r in read_json(p)["result"]["replies"]]
    if not replies or len(replies) != read_json(folder / "generated.json")["n"]:
        raise ValueError(f"Missing draws for {name}")
    return replies


def blocks(name, split="dev"):
    """Texts indexed by (patient, item and side), manner and draw."""
    replies = draws(name, split)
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


def finished(method, split="dev"):
    names = [method] if method in ("base", "q8") else [f"{method}-{s}" for s in SEEDS]
    return [
        n
        for n in names
        if (later(n) if n.startswith(f"{FOUR}/") else evaluation(split, n, "persona") / "generated.json").is_file()
    ]


def summarize(names, rng):
    """Seed-averaged rates in percent with 95% patient intervals, and their ratio."""
    data = np.array([rates(n) for n in names])
    cases = data.mean(axis=0)
    draws = cases[rng.integers(len(cases), size=(10_000, len(cases)))].mean(axis=1)
    within, between = data.mean(axis=(0, 1))
    return dict(
        within=float(100 * within),
        between=float(100 * between),
        ratio=float(between / within) if within else None,
        ci=(100 * np.percentile(draws, [2.5, 97.5], axis=0)).T.round(1).tolist(),
        seeds=(100 * data.mean(axis=1)).round(1).tolist(),
    )


def cells(result):
    if result is None:
        return [r"\pending"] * 3
    ratio = "--" if result["ratio"] is None else f"${result['ratio']:.2f}$"
    return [f"${result['within']:.1f}$", f"${result['between']:.1f}$", ratio]


def main():
    rows, fewer, absent = [], [], []
    rng = np.random.default_rng(20261228)
    for size, methods in GROUPS.items():
        body, trained = [], False
        for method, label in methods:
            names = finished(method)
            result = summarize(names, rng) if names else None
            print(size, method, result or "pending")
            if names and method not in ("base", "q8"):
                trained = True
                if len(names) < len(SEEDS):
                    fewer.append(f"{label} at {size.removeprefix('Qwen3-')}: {len(names)}")
            row = " & ".join([r"\quad " + label, *cells(result)]) + r" \\"
            # The negative framing of the paper lists only what was read.
            body.append(row if result else rf"\ifnegative\else {row} \fi")
        body = [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{size}}}}} \\", *body]
        if not trained:
            # Without a trained policy the untrained row has nothing to be compared with.
            absent.append(size)
            body = [r"\ifnegative\else", *body, r"\fi"]
        rows += body
    seeds = "We use 24 development cases and three seeds per trained model"
    seeds += f" ({', '.join(fewer)})." if fewer else "."
    seeds += rf"\framed{{}}{{ We did not measure this for {' and '.join(absent)}.}}" if absent else ""
    write(
        "interchange",
        [
            r"\begin{table}[t]",
            r"\caption{Are replies tied to a speaker? Identical pairs of replies (\%) for the same manner "
            r"and when only the manner differs. " + seeds + r"}\label{tab:interchange}",
            r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}",
            r"\toprule",
            r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{3}{c}{\textbf{Identical replies}} \\",
            r"\cmidrule(l){2-4}",
            r" & Same & Other & Ratio$\downarrow$ \\",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\end{table}",
        ],
    )


if __name__ == "__main__":
    main()
