"""Reaction against voice: every way to keep the voice, 4B on the development cases.

The x axis is DA and the y axis manner recognition, both read by Qwen3-14B. Large marks are means over seeds and small
ones single seeds. The curve is a coin: it answers every reply either by Vanilla GRPO or by intervention 3 of the same
seed (``analysis.coin``). The shaded corner holds what the rule for a remedy asks of the means. A policy appears once
all its seeds are read.

    $OCD_PY -m analysis.tradeoff
"""

import json
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from patientrsi.protocol import SEEDS

from .acl_figures import BLUE, GOLD, GREEN, INK, OUTPUT, RED, VIOLET, save
from .acl_stats import read_part
from .coin import PROTOCOL, crossed, toss
from .cross import EIGHT, FOUR, OLD, RUNS, load
from .new_seeds import NEW
from .soup import FRESH

GUESS = 25
BROWN = "#8A5A2E"
FLOOR = 86.0, 38.9  # the rule of 2026-12-28 for DA and manner recognition (analysis.verdict)
# kind -> folder, seeds, label, color, marker, size, place of the label (offset in points, alignment)
MARKS = {
    "base": (OLD, None, "Untrained", INK, "o", 6.5, (0, 6, "center")),
    "sft": (OLD, SEEDS, "SFT", VIOLET, "^", 6.5, (-6, -3, "right")),
    "dpo": (OLD, SEEDS, "DPO", BLUE, "s", 5.8, (0, 6, "center")),
    "vanilla": (OLD, SEEDS, "Vanilla GRPO", GREEN, "D", 6, (13, -13, "right")),
    "soft50": (FOUR, SEEDS, "Half update", GREEN, "o", 5.5, (-7, -9, "right")),
    "remind": (FOUR, SEEDS, "Manner\nrepeated", GOLD, "*", 10, (7, -13, "left")),
    "kl05": (FOUR, SEEDS, "KL penalty,\n0.05", BROWN, "o", 5.5, (-6, -26, "right")),
    "kl02": (FOUR, SEEDS, "0.02", BROWN, "o", 5.5, (-6, -4, "right")),
    "kl01": (FOUR, SEEDS, "0.01", BROWN, "o", 5.5, (-6, -6, "right")),
    "manner": (FOUR, SEEDS, "Manner in reward", RED, "p", 7, (6, -3, "left")),
    "near": (FOUR, SEEDS, "Trained with\nmanner repeated", GOLD, "H", 7, (6, -3, "left")),
    "listen03": (FOUR, SEEDS, "Listener, 0.3", RED, "s", 5.8, (6, 3, "left")),
    "listen1": (FOUR, SEEDS, "Listener, 1", RED, "s", 5.8, (6, 3, "left")),
    "listen3": (FOUR, SEEDS, "Listener, 3", RED, "s", 5.8, (6, 3, "left")),
    "chosen": (FOUR, SEEDS, "SFT, full\nrewards", BLUE, "o", 5.5, (0, -19, "center")),
    "chosen2": (FOUR, SEEDS, "round 2", BLUE, "o", 5.5, (0, -12, "center")),
    "sum50_75": (FOUR, SEEDS, "Sum", RED, "o", 6, (6, 2, "left")),
    "others": (FOUR, None, "Sum,\nother runs", RED, "o", 6, (-21, 0, "right")),
    "remindsum": (FOUR, SEEDS, "Sum, manner\nrepeated", GOLD, "o", 6, (6, -5, "left")),
    "balanced": (FOUR, SEEDS, "Identity reward", RED, "v", 7, (-8, -1, "right")),
}
ENDS = ("vanilla", "balanced")
PENALTY = ("kl01", "kl02", "kl05")  # drawn from the first seed on and hollow until all three are read
HIDDEN = ("others", "remindsum", "manner", "near", "chosen", "chosen2")  # in the tables only
MAIN = {"Untrained": "base", "SFT": "sft", "DPO": "dpo", "Vanilla GRPO": "vanilla"}
# At 8B, where the summary holds them.
MAIN |= {"Intervention 3": "balanced", "Sum of two updates": "sum50_75", "KL penalty": "kl05"}


def accuracies(main, single, eight=None):
    """Accuracy on new manners per (run folder, policy). Only ``single`` names every run, the others list seeds."""
    out = {}
    for folder, summary in ((OLD, main), (EIGHT, eight or {})):
        for label, kind in MAIN.items():
            if f"{label}, new" in summary:
                names = ["base"] if kind == "base" else [f"{kind}-{s}" for s in SEEDS]
                out |= {(folder, n): v for n, v in zip(names, summary[f"{label}, new"]["seeds"], strict=True)}
    for key, entry in single.items():
        name, _, what = key.rpartition(", ")
        if what == "new" and name != "Untrained":
            out[FOUR, name] = entry["mean"]
    return out


def names(kind):
    if kind == "others":  # sums of runs that did not choose the weights
        return [f"{k}-{s}" for k in FRESH for s in NEW]
    seeds = MARKS[kind][1]
    return [kind] if seeds is None else [f"{kind}-{s}" for s in seeds]


def collect(read=load):
    """Kind -> [(DA, manner) of every seed] in percent, for the kinds whose seeds are all read."""
    out = {}
    for kind, (run, *_) in MARKS.items():
        found = [read(run, n, "dev") for n in names(kind)]
        found = [x for x in found if x and "manner" in x]
        if len(found) == len(names(kind)) or (kind in PENALTY and found):
            out[kind] = [(100 * x["DA"], 100 * x["manner"]) for x in found]
    return out


def mixture(parts, manners, steps=41):
    """(DA, manner) in percent of the coin, averaged over seeds. ``parts`` and ``manners`` hold one entry per seed."""
    return [
        (
            100 * mean(mean(toss(x, p).values()) for x in parts),
            100 * mean(p * one + (1 - p) * two for one, two in manners),
        )
        for p in np.linspace(0, 1, steps)
    ]


def coin():
    parts, manners = [], []
    for seed in SEEDS:
        policies = [(MARKS[k][0], f"{k}-{seed}") for k in ENDS]
        parts.append(crossed(*(read_part("dev", "/".join(p), "core", PROTOCOL) for p in policies)))
        manners.append([load(*p, "dev")["manner"] for p in policies])
    return mixture(parts, manners)


def draw(points, curve, target):
    fig, ax = plt.subplots(figsize=(3.15, 2.2))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.175, top=0.985)
    right, top = 97, 73
    ax.fill_between([FLOOR[0], right], FLOOR[1], top, color="#E4F3EA", lw=0, zorder=1)
    ax.text(
        right - 0.6, top - 1, "rule for a remedy", ha="right", va="top", fontsize=8.5, style="italic", color="#2F7D55"
    )
    if curve:
        ax.plot(*zip(*curve, strict=True), color="#748298", lw=1.1, ls=(0, (4, 2)), zorder=3)
        x, y = curve[len(curve) // 3]
        ax.annotate("coin", (x, y), (5, 3), textcoords="offset points", fontsize=8.5, style="italic", color="#5B6B80")
    points = {k: v for k, v in points.items() if k not in HIDDEN}
    path = [[mean(v[i] for v in points[k]) for i in (0, 1)] for k in ("vanilla", *PENALTY) if k in points]
    if len(path) > 1:
        ax.plot(*zip(*path, strict=True), color=BROWN, lw=1.0, zorder=3)
    for kind, values in points.items():
        _, _, label, color, marker, size, (dx, dy, align) = MARKS[kind]
        if len(values) > 1:
            ax.plot(*zip(*values, strict=True), marker, color=color, ms=0.55 * size, alpha=0.6, zorder=4, mew=0)
        x, y = (mean(v[i] for v in values) for i in (0, 1))
        few = kind in PENALTY and len(values) < len(SEEDS)
        hollow = dict(mfc="white", mec=color, mew=1.3) if few else dict(mec="white", mew=0.7)
        ax.plot(x, y, marker, color=color, ms=size, zorder=6, **hollow)
        ax.annotate(
            label, (x, y), (dx, dy), textcoords="offset points", ha=align, fontsize=8.5, linespacing=0.9, zorder=7
        )
    ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (1, 2)), zorder=2)
    ax.text(55.4, GUESS - 0.6, "guessing", va="top", fontsize=8, color="#5B6B80")
    ax.set(xlabel="Directional agreement (%)", ylabel="Manner recognized (%)", xlim=(55, right), ylim=(17, top))
    ax.set_yticks((30, 40, 50, 60, 70))
    ax.grid()
    save(fig, target)


def stored():
    return [json.loads((RUNS / run / "unseen" / "summary.json").read_text()) for run in (OLD, FOUR, EIGHT)]


def reminded():
    """New manners of the runs whose prompt repeats the manner (``analysis.remind``), stored one file per run."""
    out = {}
    for folder in (FOUR, EIGHT):
        for f in sorted((RUNS / folder / "unseen").glob("remind-*-accuracy.json")):
            name = f.name.removeprefix("remind-").removesuffix("-accuracy.json")
            out[folder, name] = 100 * mean(json.loads(f.read_text()).values())
    return out


def main():
    points = collect()
    for kind, values in points.items():
        print(f"{kind:10s}", [tuple(round(v, 1) for v in x) for x in values])
    draw(points, coin() if all(k in points for k in ENDS) else [], OUTPUT / "tradeoff.pdf")


if __name__ == "__main__":
    main()
