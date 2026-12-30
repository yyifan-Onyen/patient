"""Bars of the manner accuracy for trained and for new manners, per policy and size, from the stored summaries.

$OCD_PY -m analysis.unseen_figure
"""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .acl_figures import BLUE, GREEN, INK, OUTPUT, VIOLET, save
from .cross import EIGHT, OLD, RUNS

COLORS = {"Untrained": INK, "SFT": VIOLET, "DPO": BLUE, "Vanilla GRPO": GREEN}
PANELS = (("trained", "Trained manners"), ("new", "New manners"))
GUESS, GAP = 25, 0.7


def places(got):
    """x, label, entry key and size of every bar. A gap separates the sizes."""
    out, x = [], 0.0
    for size, entries in got.items():
        for label in COLORS:
            if f"{label}, new" in entries:
                out.append((x, label, size))
                x += 1
        x += GAP
    return out


def draw(got, target):
    fig, axes = plt.subplots(1, 2, figsize=(3.15, 1.62), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.13, top=0.755, wspace=0.07)
    bars = places(got)
    for ax, (kind, title) in zip(axes, PANELS, strict=True):
        for x, label, size in bars:
            e = got[size][f"{label}, {kind}"]
            ax.bar(x, e["mean"], width=0.82, color=COLORS[label], zorder=3)
            low, high = e["ci"]
            ax.plot([x, x], [low, high], color="#5B6675", lw=0.9, zorder=4)
            ax.text(x, high + 1.6, f"{e['mean']:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (4, 3)), zorder=5)
        centers = {s: [x for x, _, size in bars if size == s] for s in got}
        ax.set_xticks([sum(v) / len(v) for v in centers.values()], list(centers))
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set(ylim=(0, 76), yticks=(0, 25, 50, 75), xlim=(-0.65, bars[-1][0] + 0.65))
        ax.set_title(title, fontsize=9, weight="normal", loc="left", pad=3)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Accuracy (%)", labelpad=1)
    axes[1].tick_params(axis="y", length=0)
    fig.legend(
        handles=[Patch(color=c, label=k) for k, c in COLORS.items()], loc="upper center", bbox_to_anchor=(0.55, 1.035),
        ncol=4, fontsize=8, columnspacing=0.9, handletextpad=0.35, handlelength=0.8, handleheight=0.8, frameon=False,
    )  # fmt: skip
    save(fig, target)


def main():
    paths = {size: RUNS / run / "unseen" / "summary.json" for size, run in (("4B", OLD), ("8B", EIGHT))}
    draw({k: json.loads(p.read_text()) for k, p in paths.items() if p.is_file()}, OUTPUT / "unseen.pdf")


if __name__ == "__main__":
    main()
