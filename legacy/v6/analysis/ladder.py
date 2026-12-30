"""Reaction and voice of the 4B patient under KL penalties of growing strength, and which strength may go on.

The rule was fixed before the weaker strengths were read.

A strength passes on the first seed if DA is at most five points below the mean of the six complete Vanilla runs, manner
recognition at most three points below the untrained patient, and the voice is not lost (docs/experiment/
2026-12-28_cross.md, 2026-12-29 13:15). If several pass, the one with the highest manner recognition is chosen. The
figure puts every strength between Vanilla GRPO (0) and the untrained patient, with a line through the first seed.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.ladder
"""

import json
from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_figures import OUTPUT
from .cross import FOUR, OLD, RUNS, load
from .tether import BETA
from .verdict import FULL, read, strength

LADDER = ("kl01", "kl02", "kl05")


def choose(first, vanilla, base_manner):
    """The chosen strength or None. ``first`` maps a strength to the reading of its first seed."""
    passed = {k: r for k, r in first.items() if strength([r], vanilla, base_manner)["passed"]}
    return max(passed, key=lambda k: passed[k]["manner"]) if passed else None


def margins():
    """Policy -> share of the margin between manners that it keeps on the untrained replies (analysis.same_replies)."""
    path = RUNS / FOUR / "information" / "same_replies.json"
    found = json.loads(path.read_text())
    return {
        k.split(", ")[0].split("/")[1]: v["untrained"]["slope"] for k, v in found.items() if k.endswith(", trained")
    }


def points():
    """Per position on the axis the readings of every seed: (DA, manner recognition, margin kept) in percent."""
    kept, out = margins(), {}
    for label, (run, kind) in {"0": (OLD, "vanilla"), **{str(BETA[k]): (FOUR, k) for k in LADDER}}.items():
        out[label] = []
        for seed in SEEDS:
            r = read(run, f"{kind}-{seed}", "4B")
            if r and (margin := kept.get(f"{kind}-{seed}")) is not None:
                out[label].append((100 * r["DA"], 100 * r["manner"], 100 * margin))
    base = load(OLD, "base", "dev")
    out["none"] = [(100 * base["DA"], 100 * base["manner"], 100.0)]
    return out


def draw(found, target):
    import matplotlib.pyplot as plt

    from .acl_figures import BLUE, GREEN, INK, RED, save

    labels = [k for k, v in found.items() if v]
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.55))
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.27, top=0.86, wspace=0.36)
    panels = (("Reaction", RED, (60, 97)), ("Voice", BLUE, (20, 50)), ("Sensitivity", GREEN, (0, 122)))
    for i, (ax, (title, color, limits)) in enumerate(zip(axes, panels, strict=True)):
        ax.plot(range(len(labels)), [found[k][0][i] for k in labels], color=color, lw=1.4, zorder=3)
        for x, k in enumerate(labels):
            for j, seed in enumerate(found[k]):
                look = dict(ms=4.6, mew=0.6, mec="white") if j == 0 else dict(ms=3.2, mew=0, alpha=0.45)
                ax.plot(x, seed[i], "o", color=INK if k == "none" else color, zorder=5 - (j > 0), **look)
        ax.set_title(title, fontsize=9, pad=3)
        ax.set(xlim=(-0.4, len(labels) - 0.6), ylim=limits)
        ax.set_xticks(range(len(labels)), [k.replace("0.", ".") if k != "none" else r"$\infty$" for k in labels])
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y")
    axes[1].axhline(25, color="#748298", lw=0.8, ls=(0, (1, 2)))
    axes[2].axhline(100, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
    fig.supxlabel(r"Weight $\lambda$ of the KL penalty", fontsize=8.5, y=0.0)
    save(fig, target)


def main():
    first = {k: read(FOUR, f"{k}-{SEEDS[0]}", "4B") for k in LADDER}
    if missing := [k for k, r in first.items() if r is None]:
        raise SystemExit(f"not read yet: {missing}")
    vanilla = [read(run, name, "4B")["DA"] for run, name in FULL["4B"]]
    base = load(OLD, "base", "dev")["manner"]
    print("bounds: DA", round(100 * mean(vanilla) - 5, 1), "manner", round(100 * base - 3, 1))
    for k, r in first.items():
        got = strength([r], vanilla, base)
        print(k, BETA[k], {x: round(100 * r[x], 1) for x in ("DA", "manner")}, "lost" if r["lost"] else "kept", got)
    print("chosen", choose(first, vanilla, base) or "none")
    draw(points(), OUTPUT / "ladder.pdf")


if __name__ == "__main__":
    main()
