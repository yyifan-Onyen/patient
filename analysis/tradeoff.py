"""Can a policy react and follow a new description of how to speak? One mark per 4B training run.

The x axis is DA on the development cases, the y axis the accuracy of a classifier on four manners that no policy saw in
training (``analysis.unseen``). Runs that keep both lie in the upper right. Marks appear once a run has both readings.

    $OCD_PY -m analysis.tradeoff
"""

import json
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from patientrsi.protocol import SEEDS

from .acl_figures import BLUE, GOLD, GREEN, INK, OUTPUT, RED, VIOLET, save
from .cross import FOUR, OLD, RUNS, load
from .soup import WEIGHTS

GUESS = 25
# kind -> color, marker, filled, size
STYLE = {
    "base": (INK, "o", True, 6.5),
    "sft": (VIOLET, "^", True, 6),
    "dpo": (BLUE, "s", True, 5.5),
    "vanilla": (GREEN, "D", True, 5.5),
    "vanilla_branch": (GREEN, "D", False, 5),
    "balanced": (RED, "v", True, 6.5),
    "staged": (RED, "v", False, 5.5),
    "soft": (GREEN, "o", True, 3),
    "sum": (RED, "o", True, 3),
    "chosen": (RED, "*", True, 10),
    "kl": (GOLD, "P", True, 6.5),
}
NAMED = {"base": "Untrained", "sft": "SFT", "dpo": "DPO", "balanced": "Intervention 3"}  # written beside their marks
LEGEND = {
    "vanilla": "Vanilla GRPO",
    "vanilla_branch": "Repeated",
    "staged": "Intervention 7",
    "chosen": "Sum",
    "kl": "KL",
}
CHOSEN = "sum50_75"
MAIN = {"Untrained": "base", "SFT": "sft", "DPO": "dpo", "Vanilla GRPO": "vanilla"}


def accuracies(main, single):
    """Accuracy on new manners per (run folder, policy). ``main`` lists its seeds, ``single`` names every run."""
    out = {}
    for label, kind in MAIN.items():
        values = main[f"{label}, new"]["seeds"]
        names = ["base"] if kind == "base" else [f"{kind}-{s}" for s in SEEDS]
        out |= {(OLD, n): v for n, v in zip(names, values, strict=True)}
    for key, entry in single.items():
        name, _, what = key.rpartition(", ")
        if what == "new" and name != "Untrained":
            out[FOUR, name] = entry["mean"]
    return out


def group(name):
    """Both shares are one kind. So are both strengths of the KL term, and all sums but the chosen one."""
    kind = name.rsplit("-", 1)[0]
    if kind == CHOSEN:
        return "chosen"
    return next((k for k in ("soft", "sum", "kl") if kind.startswith(k)), kind)


def lines(points):
    """Per seed, from the untrained patient over shares of the update to Vanilla GRPO, and on to intervention 3."""
    at = {n: (x, y) for n, x, y in points}
    share, joined = [], []
    for seed in {n.rsplit("-", 1)[1] for n in at if "-" in n}:
        full = at.get(f"vanilla-{seed}")
        parts = [at[n] for k in ("soft50", "soft75") if (n := f"{k}-{seed}") in at]
        if full and parts:
            share.append([at["base"], *parts, full])
        sums = sorted((w[1] / w[0], at[n]) for k, w in WEIGHTS.items() if (n := f"{k}-{seed}") in at)
        if full and sums and f"balanced-{seed}" in at:
            joined.append([full, *(xy for _, xy in sums), at[f"balanced-{seed}"]])
    return share, joined


def draw(points, target):
    """``points``: (name, DA, accuracy), both in percent."""
    fig, ax = plt.subplots(figsize=(3.15, 2.1))
    fig.subplots_adjust(left=0.125, right=0.99, bottom=0.165, top=0.885)
    for group_lines, color in zip(lines(points), (GREEN, RED), strict=True):
        for line in group_lines:
            ax.plot(*zip(*line, strict=True), color=color, lw=0.9, alpha=0.45, zorder=3)
    for name, x, y in points:
        color, marker, filled, size = STYLE[group(name)]
        face, edge = (color, "white") if filled else ("white", color)
        width = 0.7 if size > 3 else 0
        ax.plot(x, y, marker, color=color, mfc=face, mec=edge, mew=width, ms=size, zorder=5 + (size > 3))
    for kind, label in NAMED.items():
        own = [(x, y) for n, x, y in points if group(n) == kind]
        if own:
            x, y = sum(a for a, _ in own) / len(own), max(b for _, b in own)
            ax.annotate(label, (x, y), (0, 5), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.set(xlabel="DA (%)", ylabel="New manners (%)", xlim=(57, 97), ylim=(21, 92), yticks=(25, 50, 75))
    ax.grid()
    ax.set_axisbelow(True)
    seen, handles = {group(n) for n, *_ in points}, []
    for kind, label in LEGEND.items():
        if kind in seen:
            color, marker, filled, size = STYLE[kind]
            face = color if filled else "white"
            handles.append(
                Line2D([], [], color=color, marker=marker, mfc=face, mec=color, mew=0.7, ms=size, lw=0, label=label)
            )
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.02), ncol=5, fontsize=7.5, columnspacing=0.7,
        handletextpad=0.05, frameon=False,
    )  # fmt: skip
    save(fig, target)


def stored():
    return [json.loads((RUNS / run / "unseen" / "summary.json").read_text()) for run in (OLD, FOUR)]


def reminded():
    """New manners of the runs whose prompt repeats the manner (``analysis.remind``), stored one file per run."""
    files = sorted((RUNS / FOUR / "unseen").glob("remind-*-accuracy.json"))
    names = [f.name.removeprefix("remind-").removesuffix("-accuracy.json") for f in files]
    return {(FOUR, n): 100 * mean(json.loads(f.read_text()).values()) for n, f in zip(names, files, strict=True)}


def main():
    points = []
    for (run, name), y in accuracies(*stored()).items():
        x = load(run, name, "dev")
        if group(name) in STYLE and x and "DA" in x:
            points.append((name, 100 * x["DA"], y))
            print(f"{name:26s} DA {100 * x['DA']:.1f} new manners {y:.1f}")
    draw(points, OUTPUT / "tradeoff.pdf")


if __name__ == "__main__":
    main()
