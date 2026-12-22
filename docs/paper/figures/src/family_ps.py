"""Per-family PS bar chart (Figure family_ps) from the generated results table.

Reads Table 1 of docs/performance/tables.md (written by analysis/performance.py; never edited by hand) and writes
figures/family_ps.pdf. Run from docs/paper:  python -I figures/src/family_ps.py
Colors: the validated reference categorical hues (dataviz validator, light mode, adjacent pairs: all checks pass;
contrast below 3:1 is relieved by the legend and by Table main_results, which prints every value).
"""
import html
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent.parent
TABLES = PAPER.parent / "performance" / "tables.md"
OUT = PAPER / "figures" / "family_ps.pdf"
FAMILIES = ["R1", "R4", "R5", "R6", "R7", "R8"]
# (row label in tables.md, legend label, color)
ARMS = [
    ("Qwen3-4B, standard prompt (θ0)", "Untrained Qwen3-4B", "#f2a600"),
    ("Iterative SFT (rising threshold, 3 rounds)", "Iterative SFT (rising $\\tau$)", "#00b894"),
    ("DPO (1 round)", "DPO", "#f47230"),
    ("Ours", "Ours", "#257de0"),
]


def main_table_rows():
    text = TABLES.read_text(encoding="utf-8")
    block = text.split("**Table 1.**", 1)[1].split("**Table 2.**", 1)[0]
    rows = {}
    for tr in re.findall(r"<tr>(.*?)</tr>", block):
        cells = [html.unescape(re.sub(r"<sub>.*?</sub>|<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr)]
        if len(cells) == 13:
            rows[cells[0].replace(" ", "").strip()] = cells[1:]
    return rows


def main():
    rows = main_table_rows()
    values = {}
    for label, _, _ in ARMS:
        cells = rows[label]  # J_train, J_test, R1, R4, R5, R6, R7, R8, OR, F, Distinct, Copy
        values[label] = [float(c) for c in cells[2:8]]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.15, 1.6))
    width = 0.2
    for k, (label, legend, color) in enumerate(ARMS):
        xs = [i + (k - 1.5) * width for i in range(len(FAMILIES))]
        # Bars grow from 50, the PS of a patient whose replies do not depend on the practice.
        ax.bar(xs, [v - 50 for v in values[label]], bottom=50, width=width, color=color, edgecolor="white",
               linewidth=0.6, label=legend, zorder=3)
    for i, v in enumerate(values["Ours"]):  # selective direct labels: Ours only
        ax.text(i + 1.5 * width, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=5.4, color="#191919")
    ax.axhline(50, color="#555555", linewidth=0.7, zorder=4)
    ax.set_xticks(range(len(FAMILIES)))
    ax.set_xticklabels(FAMILIES)
    ax.set_ylim(50, 104)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_ylabel("PS (%)")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=2, width=0.5, colors="#333333")
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]  # two columns filled column-wise; this order reads row-wise as in ARMS
    ax.legend([handles[i] for i in order], [labels[i] for i in order], ncol=2, frameon=False, fontsize=6.4, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
