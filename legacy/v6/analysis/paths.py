"""Reaction against voice along training: every complete run of Vanilla GRPO from the untrained patient to its end.

$OCD_PY -m analysis.paths
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .acl_figures import GREEN, INK, OUTPUT, save
from .acl_tables import write
from .cross import load
from .verdict import FULL, UNTRAINED

UPDATES = (25, 50, 75, 100, 125)
GUESS = 25
HIGH = 85  # the text says how well a voice is recognized at best above this DA


def path(run, name, base, read=load):
    """(update, DA, manner) of the untrained patient and of every checkpoint that was read."""
    points = [(0, base)]
    for u in UPDATES:
        x = read(run, name if u == UPDATES[-1] else f"{name}@{u}", "dev")
        if x and "manner" in x:
            points.append((u, x))
    return [(u, 100 * x["DA"], 100 * x["manner"]) for u, x in points]


def macros(paths):
    """``paths`` of both sizes. How often a checkpoint is below its untrained patient, and the best voice at high DA."""
    trained = [(p[0][2], x, y) for p in paths for _, x, y in p[1:]]
    values = dict(
        count=len(trained),
        below=sum(y < start for start, _, y in trained),
        high=HIGH,
        best=f"{max(y for _, x, y in trained if x > HIGH):.1f}",
    )
    return [rf"\newcommand{{\path{k}}}{{{v}}}" for k, v in values.items()]


def panel(ax, size, base, paths):
    for points in paths:
        _, xs, ys = zip(*points, strict=True)
        ax.plot(xs, ys, "-", color=GREEN, lw=1.0, alpha=0.55, zorder=3)
        ax.plot(xs[1:-1], ys[1:-1], "o", color=GREEN, ms=2.6, mew=0, alpha=0.75, zorder=4)
        ax.plot(xs[-1], ys[-1], "D", color=GREEN, ms=5.6, mec="white", mew=0.7, zorder=5)
    ax.plot(100 * base["DA"], 100 * base["manner"], "o", color=INK, ms=6.4, mec="white", mew=0.7, zorder=6)
    ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.set(xlim=(62, 99), ylim=(23, 48), xticks=(65, 75, 85, 95), yticks=(25, 30, 35, 40, 45))
    ax.set_title(f"Qwen3-{size}", fontsize=9, weight="normal", loc="left", pad=3)
    ax.set_xlabel("DA (%)", labelpad=2)
    ax.grid()


def main():
    fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.85), sharey=True)
    fig.subplots_adjust(left=0.125, right=0.99, bottom=0.2, top=0.79, wspace=0.09)
    every = []
    for ax, (size, runs) in zip(axes, FULL.items(), strict=True):
        base = load(*UNTRAINED[size], "dev")
        complete = [p for run, name in runs if (p := path(run, name, base))[-1][0] == UPDATES[-1]]
        panel(ax, size, base, complete)
        every += complete
        for p in complete:
            print(size, *(f"{u}: {x:.1f}/{y:.1f}" for u, x, y in p))
    axes[0].set_ylabel("Manner (%)", labelpad=2)
    axes[1].tick_params(axis="y", length=0)
    marks = [("Untrained", INK, "o", 0), ("Along training", GREEN, ".", 1.0), ("Update 125", GREEN, "D", 0)]
    handles = [Line2D([], [], color=c, marker=m, ms=5, mec="white", mew=0.4, lw=w, label=t) for t, c, m, w in marks]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.03), ncol=3, fontsize=8, columnspacing=1.0,
        handletextpad=0.3, handlelength=1.2, frameon=False,
    )  # fmt: skip
    save(fig, OUTPUT / "paths.pdf")
    write("paths_values", lines := macros(every))
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
