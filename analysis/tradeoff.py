"""Can a policy react and follow a new description of how to speak? One mark per 4B training run.

The x axis is DA on the development cases, the y axis the accuracy of a classifier on four manners that no policy saw in
training (``analysis.unseen``). Runs that keep both lie in the upper right. Marks appear once a run has both readings.

    $OCD_PY -m analysis.tradeoff
"""

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from patientrsi.protocol import SEEDS

from .acl_figures import BLUE, GOLD, GREEN, INK, OUTPUT, RED, VIOLET, save
from .cross import FOUR, OLD, RUNS, load

GUESS = 25
# kind -> label, color, marker, filled
STYLE = {
    "base": ("Untrained", INK, "o", True),
    "sft": ("SFT", VIOLET, "^", True),
    "dpo": ("DPO", BLUE, "s", True),
    "vanilla": ("Vanilla GRPO", GREEN, "D", True),
    "vanilla_branch": ("Repeated", GREEN, "D", False),
    "balanced": ("Int. 3", RED, "v", True),
    "staged": ("Int. 7", RED, "v", False),
    "soft": ("Adapter share", GREEN, ".", True),
    "sum": ("Sum of two", RED, "*", True),
    "kl": ("With KL", GOLD, "P", True),
}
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
    """soft50 and soft75 are one kind. So are both strengths of the KL term, and all sums of two adapters."""
    kind = name.rsplit("-", 1)[0]
    return next((k for k in ("soft", "sum", "kl") if kind.startswith(k)), kind)


def draw(points, target):
    """``points``: (name, DA, accuracy), both in percent."""
    fig, ax = plt.subplots(figsize=(3.15, 2.15))
    fig.subplots_adjust(left=0.125, right=0.99, bottom=0.165, top=0.8)
    shares = {}
    for name, x, y in points:
        kind = group(name)
        _, color, marker, filled = STYLE[kind]
        face = color if filled else "white"
        size = 6.5 if marker == "." else 6
        ax.plot(x, y, marker, color=color, mfc=face, mec="white" if filled else color, mew=0.7, ms=size, zorder=5)
        if kind in ("soft", "vanilla"):
            shares.setdefault(name.rsplit("-", 1)[1], []).append((x, y, kind))
    start = next((x, y) for n, x, y in points if n == "base")
    for run in shares.values():
        if any(k == "soft" for *_, k in run):
            ax.plot(*zip(start, *sorted((x, y) for x, y, _ in run), strict=True), color=GREEN, lw=0.9, alpha=0.5)
    ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.set(xlabel="DA (%)", ylabel="New manners recognized (%)", ylim=(20, 90), yticks=(25, 50, 75))
    ax.grid()
    ax.set_axisbelow(True)
    seen = [k for k in STYLE if any(group(n) == k for n, *_ in points)]
    handles = []
    for label, color, marker, filled in (STYLE[k] for k in seen):
        face = color if filled else "white"
        handles.append(Line2D([], [], color=color, marker=marker, mfc=face, mec=color, ms=5, lw=0, label=label))
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.02), ncol=4, fontsize=7.5, columnspacing=0.8,
        handletextpad=0.1, frameon=False,
    )  # fmt: skip
    save(fig, target)


def main():
    main_, single = (json.loads((RUNS / run / "unseen" / "summary.json").read_text()) for run in (OLD, FOUR))
    points = []
    for (run, name), y in accuracies(main_, single).items():
        x = load(run, name, "dev")
        if group(name) in STYLE and x and "DA" in x:
            points.append((name, 100 * x["DA"], y))
            print(f"{name:26s} DA {100 * x['DA']:.1f} new manners {y:.1f}")
    draw(points, OUTPUT / "tradeoff.pdf")


if __name__ == "__main__":
    main()
