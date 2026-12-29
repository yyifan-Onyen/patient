"""Every control for the loss of the manner in one figure: Vanilla GRPO minus the untrained patient, in points.

Each row keeps one explanation fixed. Dots are training seeds, the mark is their mean and the line a 95% interval over
patients. Rows of the reader use the audited replies, rows of the classifier all replies. ``compute`` needs no GPU. It
caches the patient values, since the classifier has to be fitted again for words 6 to 13.

    CUDA_VISIBLE_DEVICES="" $OCD_PY -m analysis.controls
"""

import json
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ocd_bench.store import cached, digest, read_json
from patientrsi.protocol import SEEDS

from .acl_figures import GREEN, INK, OUTPUT, save
from .acl_stats import paired
from .after_opening import SKIP, WORDS, common
from .classifier import load, score
from .cross import EIGHT, FOUR, OLD, RUNS

SIZES = {"4B": OLD, "8B": EIGHT}
GROUPS = (
    ("Reader models", ("whole", "cut", "reworded", "second")),
    ("Text classifier", ("all", "after", "cold", "new")),
    ("Ideal observer", ("ideal", "ideal_new")),
)
LABELS = dict(
    whole="Qwen3-14B",
    cut="  same length",
    reworded="  other descriptions",
    second="gpt-oss-20b",
    all="All words",
    after="  words 6 to 13",
    cold="  sharper sampling",
    new="  new manners",
    ideal="Trained manners",
    ideal_new="  new manners",
)


def by_patient(rows, hit):
    out = {}
    for r in rows:
        out.setdefault(r["patient"], []).append(hit(r))
    return {p: 100 * mean(v) for p, v in out.items()}


def reading(run, name, file):
    path = RUNS / run / "evaluation" / "test" / name / "core" / f"{file}.json"
    return read_json(path)["result"] if path.exists() else None


def pairs(row, run, seed):
    """(trained, untrained) values by patient for one seed, or None if the control was not run at this size."""
    name = f"vanilla-{seed}"
    if row in ("whole", "reworded", "second"):
        file = dict(whole="voices-J14-plain", reworded="voices-J14-reworded", second="voices-O20-plain")[row]
        both = [reading(run, n, file) for n in (name, "base")]
        return all(both) and [by_patient(x, lambda r: r["heard"] == r["style"]) for x in both]
    if row == "cut":
        got = reading(run, name, "cut-J14")
        parts = [[r for r in got if r["policy"] == p] for p in ("trained", "reference")] if got else None
        return parts and [by_patient(x, lambda r: r["manner"]) for x in parts]
    if row == "all":
        home = FOUR if run == OLD else run  # where the classifier was run
        files = [RUNS / home / "classifier" / f"test-{run}-{n}-all.json" for n in (name, "base")]
        return [{p: 100 * v for p, v in read_json(f)["by"].items()} for f in files]
    if row == "after":
        a, style = load(f"{run}/base", "test")
        b, _ = load(f"{run}/{name}", "test")
        return [{p: 100 * v for p, v in score(x, style, WORDS, skip=SKIP).items()} for x in common(a, b)[::-1]]
    if row == "cold" and run == OLD:
        trained, style = load(f"{run}/{name}", "dev")
        texts = read_json(RUNS / FOUR / "sharpen" / "dev-0.1.json")["result"]
        cold = [dict(text=t, patient=r["patient"]) for t, r in zip(texts, trained, strict=True)]
        return [{p: 100 * v for p, v in score(x, style).items()} for x in (trained, cold)]
    return None


def new(run):
    """The test of new manners is stored as a summary with the paired interval over its 24 cases."""
    got = json.loads((RUNS / run / "unseen" / "summary.json").read_text())
    base, trained = got["Untrained, new"], got["Vanilla GRPO, new"]
    return dict(delta=trained["delta"], ci=trained["delta_ci"], seeds=[s - base["mean"] for s in trained["seeds"]])


def ideal(run, kind):
    """The best possible guess, from the likelihoods of the policy itself (analysis.information), 24 cases."""
    path = RUNS / FOUR / "information" / "summary.json"
    got = json.loads(path.read_text()) if path.exists() else {}
    base, *trained = (got.get(f"{run}--{n}-{kind}") for n in ("base", *(f"vanilla-{s}" for s in SEEDS)))
    if not base or not all(trained):
        return None
    values = [{i: 100 * v for i, v in enumerate(x["observer"]["cases"])} for x in (base, *trained)]
    d = paired(values[1:], values[:1] * len(trained))
    return dict(delta=d["delta"], ci=d["ci"], seeds=d["per_seed"])


def compute():
    out = {}
    for size, run in SIZES.items():
        for _, rows in GROUPS:
            for row in rows:
                if row == "new":
                    out[f"{size} {row}"] = new(run)
                    continue
                if row.startswith("ideal"):
                    if found := ideal(run, "new" if row == "ideal_new" else "trained"):
                        out[f"{size} {row}"] = found
                    continue
                found = [pairs(row, run, s) for s in SEEDS]
                if all(found):
                    d = paired([a for a, _ in found], [b for _, b in found])
                    out[f"{size} {row}"] = dict(delta=d["delta"], ci=d["ci"], seeds=d["per_seed"])
    return out


def draw(got, target):
    fig, ax = plt.subplots(figsize=(3.15, 2.6))
    fig.subplots_adjust(left=0.385, right=0.985, bottom=0.145, top=0.935)
    y, ticks, last = 0.0, [], 0
    for title, rows in GROUPS:
        if not any(f"4B {row}" in got for row in rows):
            continue
        ax.text(
            -0.625, y, title, transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK, weight="bold"
        )
        y -= 1
        for row in rows:
            ticks.append((y, LABELS[row]))
            for size, shift in (("4B", 0.17), ("8B", -0.17)):
                e = got.get(f"{size} {row}")
                if not e:
                    continue
                face = GREEN if size == "4B" else "white"
                at = y + (shift if f"8B {row}" in got else 0)
                ax.plot(e["ci"], [at, at], color=GREEN, lw=1.4, solid_capstyle="round", zorder=3)
                ax.plot(e["seeds"], [at] * len(e["seeds"]), "|", color=INK, ms=4, mew=0.8, zorder=5)
                ax.plot(e["delta"], at, "o", color=GREEN, mfc=face, mew=1, ms=4.6, zorder=4)
                last = min(last, e["ci"][0], *e["seeds"])
            y -= 1
        y -= 0.35
    ax.axvline(0, color="#748298", lw=0.8, zorder=2)
    ax.set_yticks([t for t, _ in ticks], [s for _, s in ticks], ha="left", fontsize=8.5)
    ax.tick_params(axis="y", length=0, pad=72)
    ax.set(
        ylim=(y + 0.7, 0.6),
        xlim=(last - 1.5, 2),
        xticks=(-40, -20, 0),
        xlabel="Trained $-$ untrained (points)",
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    mark = dict(color=GREEN, marker="o", ms=4.6, mew=1, lw=1.4)
    handles = [
        Line2D([], [], label="4B", **mark),
        Line2D([], [], label="8B", mfc="white", **mark),
        Line2D([], [], color=INK, marker="|", ms=4, mew=0.8, lw=0, label="one seed"),
    ]
    fig.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.03), ncol=3, fontsize=8.5, columnspacing=0.9,
        handletextpad=0.4, handlelength=1.4, frameon=False,
    )  # fmt: skip
    save(fig, target)


def main():
    inputs = [(RUNS / run / "unseen" / "summary.json").read_text() for run in SIZES.values()]
    path = RUNS / FOUR / "information" / "summary.json"
    inputs.append(path.read_text() if path.exists() else "")
    readings = sorted(
        str(p.relative_to(RUNS)) + str(p.stat().st_mtime_ns)
        for run in SIZES.values()
        for n in ("base", *(f"vanilla-{s}" for s in SEEDS))
        for p in (RUNS / run / "evaluation" / "test" / n / "core").glob("[cv]*-*.json")
    )
    key = [inputs, readings, GROUPS]
    got = cached(RUNS / FOUR / "controls" / f"{digest(key)[:12]}.json", key, compute)
    for k, e in got.items():
        print(
            f"{k:12s} {e['delta']:6.1f} [{e['ci'][0]:.1f}, {e['ci'][1]:.1f}] seeds {[round(s, 1) for s in e['seeds']]}"
        )
    draw(got, OUTPUT / "controls.pdf")


if __name__ == "__main__":
    main()
