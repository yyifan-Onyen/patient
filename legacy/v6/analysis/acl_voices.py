"""Do the four manners of speaking still sound different to a reader?

Rows are the assigned manner, columns the manner the reader picked. ``information`` is the mutual information between
the two, in bits: 2 if every manner is always heard, 0 if the pick does not depend on the assignment. A favored answer
cannot raise it, but it lowers the most it can reach, the ``entropy`` of the picks. Training seeds are never pooled for
it, since one matrix over several seeds hides what each of them still tells apart. Small samples bias it upward by about
(rows - 1)(columns - 1) / (2 n ln 2), which is subtracted.
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocd_bench.store import read_json
from patientrsi.protocol import ROOT, SEEDS
from patientrsi.traits import STYLES, folder

from .acl_figures import BLUE, INK, OUTPUT, save

ORDER = list(STYLES)
NAMES = dict(direct="Direct", reserved="Reserved", irritable="Irritable", pleasing="Pleasing")
VANILLA = [f"acl21/vanilla-{s}" for s in SEEDS]
POLICIES = dict(untrained=["acl21/base"], cut=VANILLA, vanilla=VANILLA, dpo=[f"acl21/dpo-{s}" for s in SEEDS])
TITLES = dict(untrained="Untrained", cut="Untrained, cut", vanilla="Vanilla GRPO", dpo="DPO")
READERS = dict(J14="Qwen3-14B", O20="gpt-oss-20b")


def source(policy, full, split, reader, wording):
    run, name = full.split("/")
    file = "cut-J14.json" if policy == "cut" else f"voices-{reader}-{wording}.json"
    if policy == "cut" and (reader, wording) != ("J14", "plain"):
        return None
    path = folder(run, split, name) / file
    return path if path.exists() else None


def counts(policy, split, reader="J14", wording="plain"):
    """Replies of every patient by picked manner: patients x picks, with each patient's assigned manner.

    ``policy`` is a key of POLICIES or one RUN/NAME.
    """
    paths = [source(policy, full, split, reader, wording) for full in POLICIES.get(policy, [policy])]
    if None in paths:
        return None
    seen, style = {}, {}
    for path in paths:
        for r in read_json(path)["result"]:
            style[r["patient"]] = ORDER.index(r["style"])
            row = seen.setdefault(r["patient"], np.zeros(len(ORDER)))
            if r["heard"] in ORDER:
                row[ORDER.index(r["heard"])] += 1
    ids = sorted(seen)
    return np.array([seen[p] for p in ids]), np.array([style[p] for p in ids])


def matrix(table, style):
    return np.array([table[style == s].sum(0) for s in range(len(ORDER))])


def information(m):
    """Bias-corrected mutual information in bits, with the assigned manners weighted equally."""
    p = m / m.sum(1, keepdims=True) / len(m)
    expected = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
    some = p > 0
    raw = float((p[some] * np.log2(p[some] / expected[some])).sum())
    return raw - (m.shape[0] - 1) * (m.shape[1] - 1) / (2 * m.sum() * np.log(2))


def entropy(m):
    """Entropy of the picks in bits, the ceiling of the information."""
    p = (m / m.sum(1, keepdims=True)).mean(0)
    return float(-(p[p > 0] * np.log2(p[p > 0])).sum())


def recognized(m):
    return float(100 * np.mean(np.diag(m) / m.sum(1)))


def summarize(table, style, rounds=2000, seed=21):
    """Point values with intervals over patients, drawn within each assigned manner."""
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(style == s) for s in range(len(ORDER))]
    draws = []
    for _ in range(rounds):
        pick = [rng.choice(g, len(g)) for g in groups]
        m = np.array([table[i].sum(0) for i in pick])
        draws.append((information(m), recognized(m)))
    m = matrix(table, style)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return dict(
        information=information(m),
        information_ci=[low[0], high[0]],
        recognized=recognized(m),
        recognized_ci=[low[1], high[1]],
        rows=(100 * m / m.sum(1, keepdims=True)).tolist(),
        replies=int(m.sum()),
        patients=len(style),
    )


def collect(split):
    found = {}
    for reader in READERS:
        for wording in ("plain", "reworded"):
            for policy in POLICIES:
                got = counts(policy, split, reader, wording)
                if got:
                    s = found[f"{policy}/{reader}/{wording}"] = summarize(*got)
                    if policy != "cut":
                        each = [matrix(*counts(full, split, reader, wording)) for full in POLICIES[policy]]
                        s |= dict(seeds=[information(m) for m in each], entropy=[entropy(m) for m in each])
    return found


def bits(s):
    """The information of one run, or the range over training seeds."""
    seeds = s.get("seeds") or [s["information"]]
    low, high = (f"{f(seeds):.3f}" for f in (min, max))
    return f"{low} bit" if len(seeds) == 1 else f"{low} to {high} bit"


SHADE = mpl.colors.LinearSegmentedColormap.from_list("share", ["#F4F8FC", BLUE, "#1F4E85"])


def heat(ax, rows):
    """Row percentages of assigned manners (rows) and heard ones (columns), in the order of ORDER."""
    ax.imshow(rows, cmap=SHADE, vmin=0, vmax=75, aspect="equal")
    for (i, j), v in np.ndenumerate(rows):
        weight = "bold" if i == j else "normal"
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", size=8.2, weight=weight, color="white" if v > 34 else INK)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="both", length=0, pad=1.5)
    ax.set_xticks(range(4), [NAMES[s][:3] + "." for s in ORDER], size=7.9)
    ax.set_yticks(range(4), [NAMES[s] for s in ORDER], size=8.2)
    for side in ax.spines.values():
        side.set_visible(False)


def draw(found, target, policies=("untrained", "vanilla", "dpo"), reader="J14"):
    """One small matrix per policy on a shared scale."""
    shown = [p for p in policies if f"{p}/{reader}/plain" in found]
    fig, axes = plt.subplots(1, len(shown), figsize=(219 / 72, 1.42), sharey=True, squeeze=False)
    for ax, policy in zip(axes[0], shown, strict=True):
        s = found[f"{policy}/{reader}/plain"]
        heat(ax, np.array(s["rows"]))
        ax.set_title(TITLES[policy], size=8.8, pad=3)
        ax.set_xlabel(bits(s), size=8, labelpad=2)
    fig.subplots_adjust(left=0.175, right=0.995, top=0.885, bottom=0.215, wspace=0.07)
    save(fig, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--output", type=Path, default=OUTPUT / "voices.pdf")
    p.add_argument("--data", type=Path, default=ROOT / "voices.json")
    args = p.parse_args()
    found = collect(args.split)
    for k, s in found.items():
        low, high = s["information_ci"]
        print(
            f"{k:28s} information {s['information']:.3f} [{low:.3f}, {high:.3f}]  recognized {s['recognized']:.1f} "
            f"[{s['recognized_ci'][0]:.1f}, {s['recognized_ci'][1]:.1f}]  by seed "
            + ", ".join(f"{i:.3f} of {h:.2f}" for i, h in zip(s.get("seeds", []), s.get("entropy", []), strict=True))
        )
    args.data.write_text(json.dumps(dict(split=args.split, manners=ORDER, readings=found), indent=1) + "\n")
    draw(found, args.output)


if __name__ == "__main__":
    main()
