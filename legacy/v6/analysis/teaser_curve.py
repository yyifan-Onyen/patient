"""Right panel of the teaser: reaction and voice of the 4B patient along Vanilla GRPO, on development cases.

Reaction is DA. Voice is how often the classifier of ``analysis.classifier`` finds the assigned manner in the replies.
Every value comes from a stored reading, and a missing one stops the script.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from patientrsi.protocol import SEEDS

from .acl_figures import INK, OUTPUT
from .cross import FOUR, OLD, RUNS, load
from .cross_curves import VANILLA

UPDATES = (0, 50, 75, 100, 125)
GUESS = 25
REACTION, VOICE = "#C0504D", "#4F7CAC"


def recognized(name):
    return json.loads((RUNS / FOUR / "classifier" / f"dev-acl21-{name}-all.json").read_text())["mean"]


def series(react=lambda name: 100 * load(OLD, name, "dev")["DA"], voice=recognized):
    """Two arrays, seeds by updates. All seeds start from the same untrained model."""
    names = [["base", *(VANILLA[s][u] for u in UPDATES[1:])] for s in SEEDS]
    return tuple(np.array([[read(n) for n in row] for row in names]) for read in (react, voice))


def draw(reaction, voice, target):
    fig, ax = plt.subplots(figsize=(147 / 72, 160 / 72))
    fig.subplots_adjust(left=0.13, right=0.965, bottom=0.155, top=0.945)
    for values, color, text, spot in (
        (reaction, REACTION, "Reacts as intended", (40, 94.5)),
        (voice, VOICE, "Voice recognized", (92, 60.5)),
    ):
        ax.fill_between(UPDATES, values.min(0), values.max(0), color=color, alpha=0.17, lw=0)
        ax.plot(UPDATES, values.mean(0), "-o", color=color, lw=1.9, ms=4, mec="white", mew=0.6)
        ax.text(*spot, text, color=color, weight="bold", fontsize=9.3, ha="center", va="center")
    ax.axhline(GUESS, color="#748298", lw=0.8, ls=(0, (4, 3)))
    ax.text(1, GUESS - 1.2, "guessing", color="#5B6778", fontsize=8.5, ha="left", va="top")
    ax.set(xlim=(-3, 129), ylim=(15, 100), xticks=(0, 25, 50, 75, 100, 125), yticks=(20, 40, 60, 80, 100))
    ax.tick_params(labelsize=8.5, length=2.5, pad=2)
    ax.set_xlabel("Training updates", fontsize=9.3, labelpad=2, color=INK)
    ax.grid(lw=0.5, alpha=0.8)
    fig.savefig(target)
    plt.close(fig)


def main():
    reaction, voice = series()
    for label, x in (("reaction", reaction), ("voice", voice)):
        print(label, np.round(x.mean(0), 1), "low", np.round(x.min(0), 1), "high", np.round(x.max(0), 1))
    draw(reaction, voice, OUTPUT / "src" / "curve.pdf")


if __name__ == "__main__":
    main()
