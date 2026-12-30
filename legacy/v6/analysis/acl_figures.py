"""Publication figures from recorded samples and trainer logs only."""

import argparse
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, direction
from ocd_bench.store import write_json
from patientrsi.online import FIRST
from patientrsi.protocol import ROOT, SEEDS, STEPS

from .acl_diagnostics import compare_inputs, continued_times, policy_times
from .acl_latex import method_name
from .acl_stats import evaluation, locate, read_part
from .acl_tables import OURS, PAPER, PRIMARY, load_runs

INK = "#253246"
GRID = "#DFE6EE"
BLUE = "#498ED4"
GOLD = "#F3B524"
GREEN = "#46B077"
VIOLET = "#896FAD"
RED = "#C8443C"
# The clinician turns follow the reference/alternative order of the benchmark.
BEHAVIORS = {
    "R1": ("New facts", "Open question", "Closed question"),
    "R4": ("Emotion", "Invite discussion", "Redirect"),
    "R5": ("Disclosure", "Normalize", "Express judgment"),
    "R6": ("Change talk", "Support autonomy", "Confront"),
    "R7": ("Clarification", "Plain language", "Jargon"),
    "R8": ("Correction", "Accurate summary", "Faulty summary"),
}
PAIRED_LABEL = method_name(PAPER, "Paired")
LABELS = {
    "base": "Untrained",
    "sft": "SFT",
    "dpo": "DPO",
    "vanilla": "Vanilla GRPO",
    "paired": PAIRED_LABEL,
    "anchor": PAIRED_LABEL,
    OURS: method_name(PAPER),
    "sum50_75": "Sum of\nupdates",
}
ADDED = "cross-4b-sum"  # holds the test reading of the sum of two updates
OUTPUT = PAPER / "figures"
WIDTH = 450 / 72
plt.rcParams.update(
    {
        "font.size": 9.5,
        "font.family": "STIXGeneral",
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#748298",
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def save(fig, target):
    fig.savefig(target, metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


def draw_behavior(runs, target):
    """Show the two observed means side by side across methods, in native units."""
    # Coordinates are PDF points at full manuscript width.
    width, pitch = WIDTH * 72, 26
    top, left = 29, 145 if len(runs) < 6 else 138
    height = top + pitch * len(FAMILIES) + 1
    step = (width - left) / len(runs)
    fig = plt.figure(figsize=(WIDTH, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, text, align="left", *, bold=False, size=9):
        weight = "bold" if bold else "normal"
        ax.text(x, y, text, va="center", ha=align, size=size, weight=weight, color="#222B32", linespacing=1.0)

    label(1, 14, "Behavior", bold=True, size=9.6)
    label(71, 14, "Clinician turn", bold=True, size=9.6)
    for j, method in enumerate(runs):
        title = LABELS[method].replace(" GRPO", "\nGRPO")
        label(left + step * (j + 0.5), 14, title, "center", bold=True, size=9.1 if len(runs) < 6 else 8.6)
    ax.hlines([top, height - 1], 0, width, color="#53616A", lw=0.65)
    positions = left + step * np.arange(len(runs)) + 3
    for i, family in enumerate(FAMILIES):
        behavior, ref, alt = BEHAVIORS[family]
        mid = top + (i + 0.5) * pitch
        if i:
            ax.hlines(mid - pitch / 2, 0, width, color="#C9CFD2", lw=0.42)
        label(1, mid, family, bold=True)
        label(16, mid, behavior)
        values = np.array(
            [[mean(s[family + side] for s in stats) for side in ("_good", "_bad")] for stats in runs.values()]
        )
        # Change talk has a signed scale. All probability rows share the same scale.
        low, high = {"R1": (0, 2.5), "R6": (-1, 1)}.get(family, (0, 1))
        if values.min() < low or values.max() > high:
            raise ValueError(f"{family} exceeds the plotted scale")
        scale = (step - 29) / (high - low)
        zero = positions - low * scale
        ax.vlines(zero, mid - 9, mid + 9, color="#89939A", lw=0.4, zorder=1)
        expected_higher = 0 if direction(family) > 0 else 1
        for k, turn in enumerate((ref, alt)):
            y = mid + (k - 0.5) * 10.4
            label(71, y, turn, size=8.9)
            color = "#24637A" if k == expected_higher else "#ADB9C1"
            ax.barh(y, scale * values[:, k], left=zero, height=6.3, color=color, zorder=2)
            for x, value in zip(positions, values[:, k], strict=True):
                text = f"{value:.2f}" if family in ("R1", "R6") else f"{value * 100:.1f}"
                label(x + step - 7, y, text.replace("-", "−"), "right", size=8.7)
    save(fig, target)


def checkpoint(method, seed, step):
    """The saved policy of a method at an update. Ours is Vanilla GRPO itself up to the branch."""
    return f"{'vanilla' if method == OURS and step <= FIRST else method}-{seed}@{step}"


def collect_curve(method, seed, protocol):
    values = [load_runs("dev", "base")[0]["DA"]]
    for step in range(25, STEPS, 25):
        rows = read_part("dev", checkpoint(method, seed, step), "core", protocol)
        values.append(metrics.da(rows))
    values.append(load_runs("dev", method, seeds=[seed])[0]["DA"])
    return values


def available(split, method):
    """Seeds with a finished primary summary. The new runs may be missing or incomplete."""
    root, policy = locate(method)
    folder = root / "summary" / split / PRIMARY / "core"
    return [s for s in SEEDS if (folder / f"{policy}-{s}.json").is_file()]


def has_curve(method, seed, protocol):
    """All four intermediate checkpoints and the final one have development readings."""
    steps = [evaluation("dev", checkpoint(method, seed, s), "core") / protocol for s in range(25, STEPS, 25)]
    return seed in available("dev", method) and all((f / "complete.json").is_file() for f in steps)


def draw_cost(curves, costs, target):
    # A fifth method needs a third legend row and a third line under its bar.
    many = len(curves) > 4
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.66 if many else 2.37))
    bottom, top = (0.2, 0.7) if many else (0.172, 0.745)
    fig.subplots_adjust(left=0.083, right=0.993, bottom=bottom, top=top, wspace=0.31)
    styles = {"sft": (VIOLET, "^"), "dpo": (BLUE, "s"), "vanilla": (GREEN, "D"), OURS: (RED, "v")}
    steps = np.arange(0, STEPS + 1, 25)
    for method, values in curves.items():
        color, marker = styles.get(method, (GOLD, "o"))
        ax.plot(
            steps,
            np.array(values) * 100,
            color=color,
            label=LABELS[method],
            marker=marker,
            ms=4.5,
            mec="white",
            mew=0.35,
            lw=1.8,
            clip_on=False,
        )
    ax.set_xticks(steps)
    ax.set_xlim(0, STEPS)
    ax.set_yticks([60, 70, 80, 90])
    ax.set_ylim(min(55, ax.get_ylim()[0]), max(95, ax.get_ylim()[1]))
    ax.set_xlabel("Training step", labelpad=2)
    ax.set_ylabel("Development DA (%)")
    ax.grid()
    xs = np.arange(len(costs))
    bottom = np.zeros(len(costs))
    for key, label, color in [
        ("other_training", "Training", "#A9CDEE"),
        ("judging", "Scoring", "#61BC90"),
        ("generation", "Sampling", GOLD),
        ("startup", "Setup", VIOLET),
    ]:
        minutes = np.array([mean(s[key] for s in data) / 60 for data in costs.values()])
        bars = bx.bar(xs, minutes, width=0.66, color=color, label=label, bottom=bottom)
        if key == "other_training":
            bx.bar_label(bars, fmt="%.1f", label_type="center", fontsize=9)
        elif key == "judging":
            bx.bar_label(
                bars, labels=[f"{n:.1f}" if n >= 12 else "" for n in minutes], label_type="center", fontsize=8.5
            )
        bottom += minutes
    for x, total in zip(xs, bottom, strict=True):
        bx.annotate(
            f"{total:.1f}",
            (x, total),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            weight="bold",
            fontsize=9.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
        )
    names = [LABELS[m].replace(" GRPO", "\nGRPO").replace("-", "-\n") for m in costs]
    bx.set_xticks(xs, names, fontsize=9, linespacing=1.0)
    bx.set_yticks(np.arange(0, max(bottom) + 10, 20))
    bx.set_ylim(0, max(bottom) * 1.17)
    bx.set_ylabel("Minutes per run")
    bx.grid(axis="y")
    for axis, title in [(ax, "(a) Learning curves"), (bx, "(b) Training time")]:
        axis.set_title(title, pad=45 if many else 32)
        axis.legend(
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.04),
            borderpad=0,
            borderaxespad=0,
            columnspacing=1.5,
            handletextpad=0.45,
            handlelength=1.45,
            labelspacing=0.25,
            fontsize=9.4,
        )
    save(fig, target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="paired")
    p.add_argument("--curve-protocol", default="J14-standard-none")
    p.add_argument("--only-behavior", action="store_true", help="leave the learning curves alone")
    args = p.parse_args()
    if not args.curve_protocol.startswith(PRIMARY.removesuffix("sample")):
        raise ValueError("Use one judge across checkpoints")
    methods = ["sft", "dpo", "vanilla", args.method]
    runs = {m: load_runs("test", m) for m in ("base", *methods[:3])}
    runs["sum50_75"] = load_runs("test", f"{ADDED}/sum50_75")
    tested = available("test", OURS)
    if tested:
        runs[OURS] = load_runs("test", OURS, seeds=tested)
    print("behavior.pdf", LABELS[OURS], "seeds:", tested or "pending")
    draw_behavior(runs, OUTPUT / "behavior.pdf")
    if args.only_behavior:
        return
    seeds = {m: SEEDS for m in methods}
    if has_curve(OURS, SEEDS[0], args.curve_protocol):
        seeds[OURS] = available("dev", OURS)
    print("learning_cost.pdf", LABELS[OURS], "seeds:", seeds.get(OURS, "pending"))
    costs = {
        m: [continued_times(f"{m}-{s}", f"vanilla-{s}") if m == OURS else policy_times(f"{m}-{s}") for s in seeds[m]]
        for m in seeds
    }
    for m in {args.method, OURS} & seeds.keys():
        for s in seeds[m]:
            compare_inputs(s, m, FIRST if m == OURS else 0)
    curves = {m: collect_curve(m, SEEDS[0], args.curve_protocol) for m in seeds}
    write_json(ROOT / "summary" / "timing.json", costs)
    write_json(ROOT / "summary" / "curves.json", curves)
    draw_cost(curves, costs, OUTPUT / "learning_cost.pdf")


if __name__ == "__main__":
    main()
