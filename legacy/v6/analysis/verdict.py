"""Did a run lose the voice? The rules fixed on 2026-12-28 at 20:03 (new seeds) and 20:56 (KL), on the development set.

A run lost it if Qwen3-14B recognizes the manner of speaking less often than for the untrained model of the same size,
with the whole 95% patient interval below zero, and the classifier's accuracy is below the untrained one as well.
gpt-oss-20b is printed but decides nothing.

    $OCD_PY -m analysis.verdict
"""

import argparse
import json
from math import comb
from statistics import mean

from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS

from .acl_stats import paired
from .cross import EIGHT, FOUR, OLD, RUNS, load
from .depth import SKIPPED
from .new_seeds import NEW
from .soup import FRESH

UNTRAINED = {"4B": (OLD, "base"), "8B": (EIGHT, "base")}
FULL = {
    "4B": [*((OLD, f"vanilla-{s}") for s in SEEDS), *((FOUR, f"vanilla-{s}") for s in NEW)],
    "8B": [(EIGHT, f"vanilla-{s}") for s in SEEDS],
}
KNOWN = {(OLD, f"vanilla-{s}") for s in SEEDS} | {(EIGHT, f"vanilla-{SEEDS[0]}")}  # read before the rule was fixed
KL = ("kl01", "kl02", "kl05")
SUMS = (
    "sum50_50",
    "sum75_50",
    "sum100_25",
    "sum100_50",
    "sum50_75",
    "sum75_75",
    "pair",
    "withdpo",
    "withsft",
)  # analysis.soup (23:33)
SHARES = ("soft50", "soft75")  # part of the trained adapter, judged like the KL strengths (23:15)
PARTS = tuple(SKIPPED)  # the update of some layers left out (analysis.depth, 12-29)
QUALITY = ("generic", "rubric")
DIRECT = ("manner",)  # the manner is in the reward (23:48)
PROMPT = ("remind", "near", "remindsum")  # the manner is repeated in the prompt, at test or also in training (12-29)
MAX_DA, MAX_MANNER = 0.05, 0.03


def classifier(run, name):
    for folder in (run, FOUR):
        path = RUNS / folder / "classifier" / f"dev-{run}-{name}-all.json"
        if path.exists():
            return json.loads(path.read_text())["mean"]
    return None


def second(run, name):
    path = RUNS / run / "evaluation" / "dev" / name / "core" / "voices-O20-plain.json"
    return (
        100 * mean(r["heard"] == r["style"] for r in json.loads(path.read_text())["result"]) if path.exists() else None
    )


def judge(manner, base, accuracy, base_accuracy):
    """The paired difference with its patient interval, and whether the run lost the voice."""
    d = paired([manner], [base])
    return dict(delta=d["delta"], ci=d["ci"], lost=d["ci"][1] < 0 and accuracy < base_accuracy)


def lower(k, n):
    """One-sided 95% Clopper-Pearson bound."""
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
        lo, hi = (p, hi) if tail < 0.05 else (lo, p)
    return lo


def read(run, name, size):
    got, base = load(run, name, "dev"), load(*UNTRAINED[size], "dev")
    accuracy, plain = classifier(run, name), classifier(*UNTRAINED[size])
    if not got or "manner_by" not in got or accuracy is None:
        return None
    out = judge(got["manner_by"], base["manner_by"], accuracy, plain)
    return out | dict(
        name=name, size=size, DA=got["DA"], joint=got["joint"], manner=got["manner"], case=got["case"], F=got["F"],
        OR=got["OR"], words=got["words"], accuracy=accuracy, second=second(run, name),
        easy=without(got["manner_by"], base["manner_by"]),
    )  # fmt: skip


def without(manner, base, style="pleasing"):
    """The difference without the patients of one manner, since one exaggerated style can carry a gain."""
    cases, _ = design("dev", "core")
    keep = [p for p in base if cases[p]["style"] != style]
    d = paired([{p: manner[p] for p in keep}], [{p: base[p] for p in keep}])
    return [d["delta"], *d["ci"]]


def strength(runs, vanilla, base_manner):
    """The three conditions of a KL strength. ``vanilla`` holds the DA of all six complete 4B runs."""
    da, manner = mean(r["DA"] for r in runs), mean(r["manner"] for r in runs)
    checks = dict(
        reaction=da >= mean(vanilla) - MAX_DA, voice=manner >= base_manner - MAX_MANNER,
        no_loss=not any(r["lost"] for r in runs),
    )  # fmt: skip
    return dict(DA=da, manner=manner, **checks, passed=all(checks.values()))


def show(r):
    pct = lambda x: f"{100 * x:5.1f}"  # noqa: E731
    span = lambda d, a, b: f"{100 * d:+5.1f} [{100 * a:+.1f}, {100 * b:+.1f}]"  # noqa: E731
    o20 = "  -- " if r["second"] is None else f"{r['second']:5.1f}"
    print(
        f"{r['size']} {r['name']:26s} DA {pct(r['DA'])} Joint {pct(r['joint'])} manner {pct(r['manner'])} "
        f"case {pct(r['case'])} O20 {o20} clf {r['accuracy']:5.1f} F {pct(r['F'])} OR {pct(r['OR'])} "
        f"words {r['words']:4.1f} | {span(r['delta'], *r['ci'])} no pleasing {span(*r['easy'])} "
        f"{'LOST' if r['lost'] else 'not lost'}"
    )


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = {}
    for size, runs in FULL.items():
        for run, name in runs:
            if r := read(run, name, size):
                rows[run, name] = r
                show(r)
    fresh = {k: r for k, r in rows.items() if k not in KNOWN}
    for label, group in (
        ("4B", {k: r for k, r in rows.items() if r["size"] == "4B"}),
        ("8B", {k: r for k, r in rows.items() if r["size"] == "8B"}),
        ("all", rows),
        ("new", fresh),
    ):
        n, k = len(group), sum(r["lost"] for r in group.values())
        if n:
            print(f"{label}: lost {k} of {n}, lower bound {100 * lower(k, n):.0f}%")
    base = load(*UNTRAINED["4B"], "dev")
    da = [r["DA"] for r in rows.values() if r["size"] == "4B"]
    for kind in ("balanced", *SUMS, *SHARES, *PARTS, *DIRECT, *PROMPT, *KL, *QUALITY):
        found = [r for s in (*SEEDS, *NEW) if (r := read(FOUR, f"{kind}-{s}", "4B"))]
        for r in found:
            show(r)
        first = [r for r in found if int(r["name"][-8:]) in SEEDS]
        if kind in (*SUMS, *SHARES, *PARTS, *DIRECT, *PROMPT, *KL) and len(first) == len(SEEDS) and len(da) == 6:
            print(kind, strength(first, da, base["manner"]))
    fresh = [r for kind in FRESH for s in NEW if (r := read(FOUR, f"{kind}-{s}", "4B"))]
    for r in fresh:
        show(r)
    if len(fresh) == len(FRESH) * len(NEW):  # three runs of Vanilla GRPO, each with two runs of intervention 3
        print("sums of other runs", strength(fresh, da, base["manner"]))


if __name__ == "__main__":
    main()
