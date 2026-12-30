"""Intervention 3 at the full budget: the preset rule and the numbers of the text, as macros for the manuscript.

The resumed run may finish after everything else, so the text holds a wording for each outcome and
``docs/paper/tables/three.tex`` picks one. The rule is the one of ``analysis.cross.select``, called and not copied. The
second reader is optional. Without its reading the text says so.

    $OCD_PY -m analysis.cross_three
"""

import argparse
import re
from statistics import mean

from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.protocol import SEEDS

from .acl_manner import recognition
from .acl_stats import paired
from .acl_tables import write
from .classifier import folder
from .cross import CANDIDATES, FOUR, OLD, load, select

EARLY, FULL = f"balanced-{SEEDS[0]}@50", f"balanced-{SEEDS[0]}"
PLEASING = 3


def rule(ours, vanilla):
    """The preset rule on the development cases, against every Vanilla seed and against the one of the same seed."""
    name = CANDIDATES[0]
    table = {("4B", name): {f"{name}-{SEEDS[0]}": ours}, ("4B", "vanilla"): vanilla}
    found = select(table)["results"].get(name)
    if not found:
        raise ValueError("The rule needs the per-patient readings of the run and of every Vanilla seed")
    return found


def sorry(run, name, cards, items):
    """Share of all sampled replies of the pleasing patients that contain the word."""
    patient = {it["item_id"]: it["patient_id"] for it in items}
    files = sorted(folder(run, "dev", name).glob("sample-*.json"))
    replies = [r for f in files for r in read_json(f)["result"]["replies"] if pleases(cards, patient[r["item_id"]])]
    said = [bool(re.search(r"\bsorry\b", r["text"], re.I)) for r in replies]
    return mean(said)


def share(x):
    return f"{100 * x:.1f}"


def pleases(cards, patient):
    return cards[patient]["style"] == "pleasing"


def gain(name, base, cards):
    """Recognition of the manner by the first reader minus that of the untrained patient, without pleasing patients."""
    keep = [p for p in base["manner_by"] if not pleases(cards, p)]
    return paired([{p: name["manner_by"][p] for p in keep}], [{p: base["manner_by"][p] for p in keep}])["delta"]


def second(name):
    """Manner recognition by the second reader and its gain without pleasing patients, or None without a reading."""
    ours, part = (recognition([f"{FOUR}/{name}"], "dev", "O20", "plain", without) for without in (None, PLEASING))
    if not ours:
        return None
    base = recognition([f"{OLD}/base"], "dev", "O20", "plain", PLEASING)
    return mean(ours.values()), paired([part], [base])["delta"]


def loss(delta):
    """Reaction relative to Vanilla GRPO in words, for a difference in percentage points."""
    size = f"{abs(delta):.1f}"
    if float(size) == 0:
        return "as well"
    return f"{size} points {'better' if delta > 0 else 'less well'}"


def macros(values, checks, met, extra):
    """The switches and one macro per number. ``checks`` are the DA parts of the rule, ``extra`` tells of reader two."""
    flags = dict(three=True, threemet=met, threeworse=not all(checks), threesecond=extra)
    return [
        *(rf"\{name}{str(bool(on)).lower()}" for name, on in flags.items()),
        *(rf"\newcommand{{\three{k}}}{{{v}}}" for k, v in values.items()),
    ]


def collect():
    ours = load(FOUR, FULL, "dev")
    if not ours or "manner" not in ours:
        return [r"\threefalse"]
    early, base = load(FOUR, EARLY, "dev"), load(OLD, "base", "dev")
    vanilla = {f"vanilla-{s}": load(OLD, f"vanilla-{s}", "dev") for s in SEEDS}
    start = load(OLD, f"vanilla-{SEEDS[0]}@50", "dev")
    own = vanilla[f"vanilla-{SEEDS[0]}"]
    result = rule(ours, vanilla)
    for against in ("all_seeds", "own_seeds"):
        print(against, "met" if result[against]["proceed"] else "NOT met", result[against]["checks"])
    cards, items = design("dev", "core")
    values = {"StartSorry": f"{100 * sorry(OLD, 'base', cards, items):.0f}"}
    for tag, x, name, other in (("Early", early, EARLY, start), ("", ours, FULL, own)):
        values |= {f"{tag}DA": share(x["DA"]), f"{tag}Joint": share(x["joint"]), f"{tag}Manner": share(x["manner"])}
        values |= {f"{tag}VanillaDA": share(other["DA"]), f"{tag}Gain": f"{100 * gain(x, base, cards):+.1f}"}
        values[f"{tag}Sorry"] = f"{100 * sorry(FOUR, name, cards, items):.0f}"
        if got := second(name):
            values |= {f"{tag}Second": share(got[0]), f"{tag}SecondGain": f"{100 * got[1]:+.1f}"}
    values["Loss"] = loss(100 * (ours["DA"] - own["DA"]))
    checks = [result[k]["checks"]["DA"] for k in ("all_seeds", "own_seeds")]
    return macros(values, checks, result["proceed"], "Second" in values)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    lines = collect()
    print(*lines, sep="\n")
    write("three", lines)


if __name__ == "__main__":
    main()
