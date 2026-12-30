"""Reaction against voice at 8B on the development cases, for the replies as sampled and for the spoken words alone.

As ``analysis.tradeoff``, with the rule for a remedy at 8B (docs/experiment/2026-12-28_cross.md, 2026-12-29 05:18). An
arrow leads from the replies as sampled to their spoken words (``analysis.spoken``). Marks average the seeds read so
far.

    PATIENT_CONFIG=eight.yaml $OCD_PY -m analysis.tradeoff_eight
"""

from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_figures import BLUE, GOLD, GREEN, INK, OUTPUT, RED, VIOLET, save
from .cross import EIGHT, load
from .tradeoff import BROWN, GUESS

SPOKEN = f"{EIGHT}-spoken"
FLOOR = 85.6, 41.4
# kind -> label, color, marker, size, place of the label (offset in points, alignment)
MARKS = {
    "base": ("Untrained", INK, "o", 6.5, (3, 5, "left")),
    "sft": ("SFT", VIOLET, "^", 6.5, (0, -13, "center")),
    "dpo": ("DPO", BLUE, "s", 5.8, (6, -3, "left")),
    "vanilla": ("Vanilla GRPO", GREEN, "D", 6, (0, -13, "center")),
    "remind": ("Manner\nrepeated", GOLD, "*", 10, (7, -3, "left")),
    "balanced": ("Identity reward", RED, "v", 7, (-7, 3, "right")),
    "kl05": ("KL penalty, 0.05", BROWN, "o", 5.5, (-6, -14, "center")),
    "kl10": ("KL penalty, 0.1", BROWN, "h", 6, (-6, 4, "right")),
    "sum50_75": ("Sum, 0.5 + 0.75", RED, "o", 6, (7, 0, "left")),
    "sum50_50": ("Sum, 0.5 + 0.5", RED, "s", 5.5, (-2, -12, "right")),
}


def collect(run, read=load):
    """Kind -> [(DA, manner) of every seed that is read] in percent."""
    out = {}
    for kind in MARKS:
        names = [kind] if kind == "base" else [f"{kind}-{s}" for s in SEEDS]
        found = [x for n in names if (x := read(run, n, "dev")) and "manner" in x]
        if found:
            out[kind] = [(100 * x["DA"], 100 * x["manner"]) for x in found]
    return out


def center(values):
    return tuple(mean(v[i] for v in values) for i in (0, 1))


def draw(sampled, said, target):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.15, 2.35))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.165, top=0.985)
    right, top = 99, 88
    ax.fill_between([FLOOR[0], right], FLOOR[1], top, color="#E4F3EA", lw=0, zorder=1)
    look = dict(ha="right", va="top", fontsize=8.5, style="italic", color="#2F7D55")
    ax.text(right - 0.6, top - 1, "rule for a remedy", **look)
    for kind, values in sampled.items():
        label, color, marker, size, (dx, dy, align) = MARKS[kind]
        x, y = center(values)
        if moved := kind in said:
            end, values = center(said[kind]), said[kind]
            if abs(end[1] - y) > 2:
                ax.plot(x, y, marker, mfc="white", mec=color, mew=1.2, ms=size, zorder=5)
                arrow = dict(arrowstyle="->", color=color, lw=0.9, shrinkA=4, shrinkB=4)
                ax.annotate("", end, (x, y), arrowprops=arrow, zorder=4)
            x, y = end
        if len(values) > 1:
            ax.plot(*zip(*values, strict=True), marker, color=color, ms=0.5 * size, alpha=0.4, mew=0, zorder=4)
        ax.plot(x, y, marker, color=color, ms=size, mec="white", mew=0.7, zorder=6 + moved)
        place = dict(textcoords="offset points", ha=align, fontsize=8.5, linespacing=0.9, zorder=8)
        ax.annotate(label, (x, y), (dx, dy), **place)
    ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (1, 2)), zorder=2)
    ax.text(47.5, GUESS - 0.6, "guessing", va="top", fontsize=8, color="#5B6B80")
    ax.set(xlabel="Directional agreement (%)", ylabel="Manner recognized (%)", xlim=(47, right), ylim=(17, top))
    ax.set_yticks((30, 40, 50, 60, 70, 80))
    ax.grid()
    save(fig, target)


def main():
    sampled, said = collect(EIGHT), collect(SPOKEN)
    for kind, values in sampled.items():
        rows = (values, said.get(kind, []))
        print(f"{kind:10s}", *([tuple(round(v, 1) for v in x) for x in part] for part in rows))
    # A kind is moved to its spoken words only if every seed has both readings.
    draw(sampled, {k: v for k, v in said.items() if len(v) == len(sampled[k])}, OUTPUT / "tradeoff_eight.pdf")


if __name__ == "__main__":
    main()
