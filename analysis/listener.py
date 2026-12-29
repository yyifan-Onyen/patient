"""How many replies does a listener need to tell the four manners of a patient apart?

A single reply may say little about the manner while a session says enough. We take the likelihoods of
``analysis.information`` and add them over replies to different clinician lines of the same patient. The ideal
listener picks the manner under which all of them together are most likely. It knows the policy, so no human or
model listener can be right more often on average. Replies to different lines are drawn independently here, each
after its own history.

    $OCD_PY -m analysis.listener
"""

import argparse
import json

import numpy as np

from patientrsi.protocol import SEEDS

from .cross import EIGHT, FOUR, OLD, RUNS
from .new_seeds import NEW

COUNTS = tuple(range(1, 13))  # there are twelve lines per patient
TOSSES = 400
GOAL = 0.9
POLICIES = {
    "4B": {
        "Untrained": [f"{OLD}/base"],
        "SFT": [f"{OLD}/sft-{s}" for s in SEEDS],
        "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
        "Vanilla GRPO": [*(f"{OLD}/vanilla-{s}" for s in SEEDS), *(f"{FOUR}/vanilla-{s}" for s in NEW)],
        "Intervention 3": [f"{FOUR}/balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
    },
    "8B": {
        "Untrained": [f"{EIGHT}/base"],
        "Vanilla GRPO": [f"{EIGHT}/vanilla-{s}" for s in SEEDS],
        "Intervention 3": [f"{EIGHT}/balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"{EIGHT}/sum50_75-{s}" for s in SEEDS],
    },
}


def stored(full, kind):
    """Case -> manner -> array (line, draw, manner asked) of log likelihoods, or None if the scores are missing."""
    folder = RUNS / (EIGHT if full.startswith(EIGHT) else FOUR) / "information"
    paths = [folder / f"{full.replace('/', '--')}-{kind}-{part}.json" for part in ("replies", "scores")]
    if not all(p.exists() for p in paths):
        return None
    replies, scores = (json.loads(p.read_text())["result"] for p in paths)
    return arrange(replies, scores)


def arrange(replies, scores):
    manners = list(dict.fromkeys(r["manner"] for r in replies))
    out = {}
    for r, s in zip(replies, scores, strict=True):
        case, line = "-".join(r["context"].split("-")[:2]), (r["context"], r["side"])
        place = out.setdefault(case, {}).setdefault(manners.index(r["manner"]), {})
        place.setdefault(line, []).append([s[f"{m}|{r['side']}"] for m in manners])
    return {c: {m: np.array(list(lines.values())) for m, lines in by.items()} for c, by in out.items()}


def heard(cases, seed=0):
    """Case -> accuracy after 1, 2, ... replies to different lines in random order. Ties count by their share."""
    rng, out = np.random.default_rng(seed), {}
    for case, by in cases.items():
        rows = []
        for manner, x in by.items():
            lines, draws, _ = x.shape
            order = rng.permuted(np.tile(np.arange(lines), (TOSSES, 1)), axis=1)
            total = np.cumsum(x[order, rng.integers(0, draws, order.shape)], axis=1)
            best = np.isclose(total, total.max(-1, keepdims=True))
            rows.append((best[..., manner] / best.sum(-1)).mean(0))
        out[case] = np.mean(rows, axis=0)
    return out


def needed(curve):
    """The smallest number of replies with an accuracy of at least GOAL, or None."""
    return next((n for n, a in zip(COUNTS, curve, strict=True) if a >= GOAL), None)


def interval(curves, rounds=10_000, seed=1):
    """95% interval over patients of the mean over the runs. ``curves`` holds one case -> accuracy per run."""
    cases = sorted(curves[0])
    table = np.array([[c[k] for k in cases] for c in curves]).mean(0)
    picks = np.random.default_rng(seed).integers(0, len(cases), (rounds, len(cases)))
    return np.percentile(table[picks].mean(1), [2.5, 97.5], axis=0)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out = {}
    for size, policies in POLICIES.items():
        for label, names in policies.items():
            for kind in ("trained", "new"):
                found = [x for n in names if (x := stored(n, kind))]
                if len(found) != len(names):
                    continue
                heards = [heard(x) for x in found]
                curves = [np.mean(list(h.values()), axis=0) for h in heards]
                pooled, (low, high) = np.mean(curves, axis=0), interval(heards)
                out[f"{size}, {label}, {kind}"] = [list(map(float, c)) for c in curves]
                print(
                    f"{size} {label:19s} {kind:8s}",
                    " ".join(
                        f"{n}:{100 * pooled[n - 1]:.1f}[{100 * low[n - 1]:.1f},{100 * high[n - 1]:.1f}]"
                        for n in (1, 2, 6, 12)
                    ),
                    f"| replies for {GOAL:.0%}: {[needed(c) for c in curves]}, mean {needed(pooled)}",
                    "| after twelve:",
                    [round(100 * float(c[-1]), 1) for c in curves],
                )
    (RUNS / FOUR / "information" / "listener.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
