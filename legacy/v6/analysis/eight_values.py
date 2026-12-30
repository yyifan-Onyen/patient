"""Numbers of Vanilla GRPO at 8B that the text quotes, as macros over every run whose test replies have been read.

A run counts as soon as it has a test reading, so the text can never quote the first run alone.
"""

import json
from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_interchange import finished, rates
from .acl_manner import counts, eight, recognition, summarize
from .acl_stats import paired
from .acl_tables import write
from .cross import EIGHT, RUNS, load

PLEASING = 3  # index of the manner in the readings
NUMBER = {1: "one", 2: "two", 3: "three"}


def listed(values, digits=1, unit=r"\%"):
    """96.5\\% and 83.3\\%, or a, b and c, in the order of the seeds."""
    texts = [f"{v:.{digits}f}{unit}" for v in values]
    return " and ".join([", ".join(texts[:-1]), texts[-1]]) if len(texts) > 1 else texts[0]


def span(values):
    """4.4, or 3.1 to 4.4."""
    low, high = f"{min(values):.1f}", f"{max(values):.1f}"
    return low if low == high else f"{low} to {high}"


def macros(base, runs, classifier, information, same, other, second, second_loss):
    """``runs`` are the summaries of the runs, the other lists follow the same order."""
    da = [100 * r["DA"] for r in runs]
    gain = [x - 100 * base["DA"] for x in da]
    out = dict(
        runs=NUMBER[len(runs)],
        note="" if len(runs) == len(SEEDS) else f" (mean of {NUMBER[len(runs)]} runs)",
        DA=f"{mean(da):.1f}",
        DAeach=listed(da),
        gain=f"{mean(gain):.1f}",
        gaineach=listed(gain, unit=""),
        F=f"{100 * mean(r['F'] for r in runs):.1f}",
        classifier=f"{mean(classifier):.1f}",
        classifiereach=listed(classifier),
        manner=f"{100 * mean(r['manner'] for r in runs):.1f}",
        second=f"{mean(second):.1f}",
        secondloss=span(second_loss),
        information=f"{max(information):.3f}",
        same=f"{mean(same):.1f}",
        other=f"{mean(other):.1f}",
    )
    return [rf"\newcommand{{\eight{k}}}{{{v}}}" for k, v in out.items()]


def baselines(base, runs):
    """``runs`` maps SFT and DPO to their finished runs. The note disappears once both have all seeds."""
    counts = sorted({len(r) for r in runs.values()})
    note = "" if counts == [len(SEEDS)] else f", SFT and DPO at 8B have {' or '.join(NUMBER[n] for n in counts)}"
    gain = 100 * (mean(r["DA"] for r in runs["dpo"]) - base["DA"])
    return [rf"\newcommand{{\eightdpogain}}{{{gain:.1f}}}", rf"\newcommand{{\eightbaselinenote}}{{{note}}}"]


def main():
    names = [n.split("/")[1] for n in eight()]
    recognized = [
        json.loads((RUNS / EIGHT / "classifier" / f"test-{EIGHT}-{n}-all.json").read_text())["mean"] for n in names
    ]
    information = [summarize(*counts(f"{EIGHT}/{n}", "test", "J14", "plain"))["information"] for n in names]
    second = [summarize(*counts(f"{EIGHT}/{n}", "test", "O20", "plain"))["recognized"] for n in names]
    keep = ("test", "O20", "plain", PLEASING)
    start = recognition([f"{EIGHT}/base"], *keep)
    second_loss = [-100 * paired([recognition([f"{EIGHT}/{n}"], *keep)], [start])["delta"] for n in names]
    pairs = [100 * rates(n).mean(0) for n in finished(f"{EIGHT}/vanilla")]
    if len(pairs) != len(names):
        raise ValueError("Every run needs its replies with changed manners")
    lines = macros(
        load(EIGHT, "base", "test"),
        [load(EIGHT, n, "test") for n in names],
        recognized,
        information,
        [p[0] for p in pairs],
        [p[1] for p in pairs],
        second,
        second_loss,
    )
    found = {m: [x for s in SEEDS if (x := load(EIGHT, f"{m}-{s}", "test"))] for m in ("sft", "dpo")}
    lines += baselines(load(EIGHT, "base", "test"), found)
    write("eight_values", lines)
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
