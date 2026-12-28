"""Does an identity reward do better than stopping Vanilla GRPO early? Development figure and table.

Both read stored summaries and trait readings through ``cross.load``. A run without them is left out of the figure,
which then says how many are missing, and is a red dash in the table.
"""

import argparse
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from patientrsi.protocol import SEEDS

from .acl_figures import BLUE, GOLD, GREEN, INK, OUTPUT, PAIRED_LABEL, RED, VIOLET, WIDTH, save
from .acl_tables import write
from .cross import FOUR, OLD, against_all, contrast, load

UPDATES = (50, 75, 100, 125)
PANELS = (("manner", "Manner (%)", 25), ("joint", "Joint (%)", 6.25), ("case", "Case (%)", 25))
REFERENCES = {
    "Untrained": (INK, "o", ["base"]),
    "SFT": (VIOLET, "^", [f"sft-{s}" for s in SEEDS]),
    "DPO": (BLUE, "s", [f"dpo-{s}" for s in SEEDS]),
    PAIRED_LABEL: (GOLD, "o", [f"anchor-{s}" for s in SEEDS]),
}
VANILLA = {s: {u: f"vanilla-{s}" + (f"@{u}" if u < UPDATES[-1] else "") for u in UPDATES} for s in SEEDS}
# Numbers follow the design history of the paper: (number, seed, {update: name}).
IDENTITY = [
    ("3", SEEDS[0], {50: f"balanced-{SEEDS[0]}@50", 125: f"balanced-{SEEDS[0]}"}),
    ("5", SEEDS[0], {50: f"gated-{SEEDS[0]}@50", 75: f"gated-{SEEDS[0]}@75"}),
    ("6", SEEDS[0], {50: f"gated_own-{SEEDS[0]}@50"}),
    ("7", SEEDS[0], {125: f"staged-{SEEDS[0]}"}),
    ("7", SEEDS[1], {125: f"staged-{SEEDS[1]}"}),
]
FULL = IDENTITY[0][2][UPDATES[-1]]


def readings():
    """Every policy of the comparison: name -> summary, or None if a reading is missing."""
    old = [n for _, _, names in REFERENCES.values() for n in names]
    old += [n for by in VANILLA.values() for n in by.values()]
    new = [n for _, _, by in IDENTITY for n in by.values()]
    return {n: load(run, n, "dev") for run, names in ((OLD, old), (FOUR, new)) for n in names}


def size(update):
    return 3.2 + 2.6 * (update - UPDATES[0]) / (UPDATES[-1] - UPDATES[0])


def place(ax, points, labels, lines, reach=(8.5, 11, 14, 18, 23)):
    """Put each number beside its point, away from every point, every joining line and every other number."""
    ax.figure.canvas.draw()
    unit = 72 / ax.figure.dpi
    where = {k: ax.transData.transform(v) * unit for k, v in points.items()}
    box = ax.get_window_extent()
    low, high = np.array(box.min) * unit + 4, np.array(box.max) * unit - 4
    taken = list(where.values())
    for line in lines:
        ends = ax.transData.transform(line) * unit
        for a, b in pairwise(ends):
            taken += list(np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / 3))))
    for key, text in labels:
        best = None
        for r in reach:
            for angle in np.arange(0, 360, 30):
                spot = where[key] + r * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                if (spot < low).any() or (spot > high).any():
                    continue
                room = min(np.hypot(*(spot - t)) for t in taken)
                # Prefer the closest free place. Seven points clear a marker or a digit.
                score = (min(room, 7.5), -r)
                if best is None or score > best[0]:
                    best = score, spot
        spot = best[1]
        taken.append(spot)
        ax.annotate(
            text,
            points[key],
            xytext=spot - where[key],
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.5,
            weight="bold",
            color=RED,
            arrowprops=dict(arrowstyle="-", color=RED, lw=0.5, shrinkA=3.4, shrinkB=1.5),
            zorder=6,
        )


def draw(data, target):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.92))
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.175, top=0.79, wspace=0.27)
    for ax, (key, label, chance) in zip(axes, PANELS, strict=True):
        point = {n: (100 * x["DA"], 100 * x[key]) for n, x in data.items() if x and key in x}

        def mark(name, color, marker, ms, z=4, spots=point, axis=ax):
            if name in spots:
                axis.plot(*spots[name], marker, color=color, ms=ms, mec="white", mew=0.5, zorder=z)

        lines = []

        def join(names, color, style="-", spots=point, axis=ax, kept=lines):
            line = [spots[n] for n in names if n in spots]
            if len(line) > 1:
                kept.append(line)
                axis.plot(*zip(*line, strict=True), style, color=color, lw=1.1, alpha=0.75, zorder=3)

        for color, marker, names in REFERENCES.values():
            for n in names:
                mark(n, color, marker, 5.8)
        for by in VANILLA.values():
            join(by.values(), GREEN)
            for u, n in by.items():
                mark(n, GREEN, "D", size(u) * 0.9)
        labels = []
        for number, seed, by in IDENTITY:
            # The last version leaves Vanilla GRPO of its seed at update 75.
            join(
                [VANILLA[seed][75], *by.values()] if number == "7" else by.values(), RED, ":" if number == "7" else "-"
            )
            for u, n in by.items():
                mark(n, RED, "v", size(u) + 1, 5)
                if n in point:
                    labels.append((n, number))
        ax.set_xlabel("Development DA (%)", labelpad=2)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10], integer=True))
        ax.set_title(label, fontsize=9.5, weight="normal", loc="left", pad=4)
        ax.grid()
        if point:
            ys = [y for _, y in point.values()]
            pad = 0.09 * max(max(ys) - min(ys), 5)
            ax.set_ylim(min(ys) - pad, max(ys) + pad)
            ax.margins(x=0.06)
            if ax.get_ylim()[0] < chance < ax.get_ylim()[1]:
                ax.axhline(chance, color="#748298", lw=0.8, ls=(0, (4, 3)), zorder=2)
            place(ax, point, labels, lines)
        else:
            ax.set(xlim=(55, 97), ylim=(0, 100))
        if missing := sorted(set(data) - set(point)):
            print("Not in the panel", key, *missing)
    keys = [(label, color, marker) for label, (color, marker, _) in REFERENCES.items()]
    keys += [("Vanilla GRPO", GREEN, "D"), ("With an identity reward", RED, "v")]
    handles = [
        Line2D([], [], color=c, marker=m, ms=5.5, mec="white", mew=0.4, lw=1.1 if m in "Dv" else 0, label=name)
        for name, c, m in keys
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.02), ncol=len(handles), fontsize=9,
        columnspacing=1.3, handletextpad=0.35, handlelength=1.3,
    )  # fmt: skip
    save(fig, target)


COLUMNS = ("DA", "joint", "manner", "case", "F", "OR")


def cells(entry):
    return [r"\pending" if not entry or k not in entry else f"${100 * entry[k]:.1f}$" for k in COLUMNS]


def table(data):
    def row(label, seed, update, entry):
        return " & ".join([label, str(SEEDS.index(seed) + 1), str(update), *cells(entry)]) + r" \\"

    # The rule averages all three Vanilla seeds, so the third one is shown at its end.
    shown = [(SEEDS[0], 50), (SEEDS[0], 75), (SEEDS[0], 125), (SEEDS[1], 75), (SEEDS[1], 125), (SEEDS[2], 125)]
    out = [" & ".join(["Untrained", "--", "0", *cells(data["base"])]) + r" \\"]
    out += [row("Vanilla", s, u, data[VANILLA[s][u]]) for s, u in shown]
    out.append(r"\midrule")
    for number, seed, by in IDENTITY:
        out += [row(number, seed, u, data[n]) for u, n in by.items() if data[n]]
    pending = r" \pending{} marks readings we do not have." if any(r"\pending" in s for s in out) else ""
    return [
        r"\begin{table}[t]",
        r"\caption{4B \version{}s (by number) on 60 development cases (\%). Upd.\ counts updates. Man.\ and Case are "
        r"recognition (chance 25\%). We stopped 1, 2 and 4 on training samples."
        + ("" if data[FULL] else " The resumed run of 3 was not finished.")
        + pending
        + r"}\label{tab:interventions}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r"\textbf{Run} & Seed & Upd. & DA$\uparrow$ & Joint$\uparrow$ & Man.$\uparrow$ & Case$\uparrow$ "
        r"& F$\downarrow$ & OR$\downarrow$ \\",
        r"\midrule",
        *out,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def three(data):
    """Macros of the manuscript for intervention 3 at the full budget, next to Vanilla GRPO of the same seed."""
    ours, base = data[FULL], data[VANILLA[SEEDS[0]][UPDATES[-1]]]
    if not ours or "manner" not in ours:
        return [r"\threefalse"]
    mean = sum(data[by[UPDATES[-1]]]["DA"] for by in VANILLA.values()) / len(VANILLA)
    if ours["DA"] >= mean - 0.02:
        print("CHECK THE TEXT: intervention 3 passes the DA part of the rule, so it may not have missed it")
    values = dict(DA=ours["DA"], Loss=base["DA"] - ours["DA"], Manner=ours["manner"], Joint=ours["joint"])
    values |= dict(VanillaDA=base["DA"], VanillaManner=base["manner"])
    return [r"\threetrue", *(rf"\newcommand{{\three{k}}}{{{100 * v:.1f}}}" for k, v in values.items())]


MEASURES = (("DA", "DA"), ("joint", "Joint"), ("manner", "Manner"), ("case", "Case"))


def differences(data, method="staged"):
    """The last version minus Vanilla GRPO: against every seed, the shared seeds, and one seed at a time."""
    ours = {s: data[f"{method}-{s}"] for s in SEEDS[:2]}
    base = {s: data[VANILLA[s][UPDATES[-1]]] for s in SEEDS}
    if not all(x and "joint" in x for x in (*ours.values(), *base.values())):
        return None

    def pick(seeds, others):
        return {
            ("4B", method): {f"{method}-{s}": ours[s] for s in seeds},
            ("4B", "vanilla"): {f"vanilla-{s}": base[s] for s in others},
        }

    out = [against_all(pick(SEEDS[:2], SEEDS), "4B", method), contrast(pick(SEEDS[:2], SEEDS[:2]), "4B", method)]
    return out + [contrast(pick([s], [s]), "4B", method) for s in SEEDS[:2]]


def difference_table(found):
    rows = []
    for key, label in MEASURES:
        rows.append(" & ".join([label, *(f"${100 * x[key]['delta']:+.1f}$" for x in found)]) + r" \\")
        spans = ("[{:+.1f},{:+.1f}]".format(*(100 * v for v in x[key]["ci"])) for x in found)
        rows.append(" & ".join(["", *(rf"\scriptsize$ {s}$" for s in spans)]) + r" \\")
    return [
        r"\begin{table}[t]",
        r"\caption{\Version{} 7 minus Vanilla GRPO on 60 development cases, in percentage points. Brackets hold 95\% "
        r"intervals over patients. They leave out variation between training seeds. The rule used the first two "
        r"columns.}\label{tab:difference}",
        r"\centering\footnotesize\setlength{\tabcolsep}{1.4pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & Three seeds & Same seeds & Seed 1 & Seed 2 \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    data = readings()
    for name, x in data.items():
        keys = [k for k in ("DA", "joint", "manner", "case") if x and k in x]
        print(f"{name:22}", " ".join(f"{k} {100 * x[k]:.1f}" for k in keys) or "pending")
    draw(data, OUTPUT / "early_stopping.pdf")
    write("interventions", table(data))
    write("three", three(data))
    if found := differences(data):
        write("difference", difference_table(found))
        for x in found:
            print({k: (round(100 * x[k]["delta"], 1), [round(100 * v, 1) for v in x[k]["ci"]]) for k, _ in MEASURES})


if __name__ == "__main__":
    main()
