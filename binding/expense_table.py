"""Convert the verified ledgers into small camera-size tables."""

import argparse
from pathlib import Path
from statistics import mean

from . import expenditure, timing
from .assessment import TRIALS
from .freeze import load, verified
from .time_audit import DEST

SIZES = (4, 8)
PAPER = Path("docs/paper/binding")
FAMILIES = [
    (
        "Direct",
        [
            ("base/" + k, v)
            for k, v in [
                ("paired", "Linked"),
                ("shuffle", "Shuffled"),
                ("hard", "Difficulty"),
                ("uncertain", "Uncertainty"),
                ("uniform", "Uniform"),
                ("vanilla", "Vanilla"),
                ("sft", "SFT"),
                ("dpo", "DPO"),
                ("ppo", "PPO"),
            ]
        ],
    ),
    (
        "Recall",
        [
            ("recall/" + k, v)
            for k, v in [
                ("paired", "Linked"),
                ("shuffle", "Shuffled"),
                ("uniform", "Uniform"),
                ("vanilla", "Vanilla"),
            ]
        ]
        + [("form/sft", "SFT"), ("form/dpo", "DPO")],
    ),
    ("Visible", [("form/suggested", "Word"), ("form/evidence", "Answer and word")]),
    (
        "Controls",
        [
            ("base/paired+anchor", "Initialized"),
            ("base/paired+low", "Small step"),
            ("base/relative", "Relative"),
            ("base/jointnorm", "Joint norm"),
            ("base/signal", "Signal"),
            ("base/signalshuffle", "Shuffled signal"),
        ],
    ),
]


def table(title, header, rows):
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}",
        r"\toprule & &\multicolumn{4}{c}{4B} & \multicolumn{4}{c}{8B}\\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        title + 2 * (" & " + header) + r"\\",
        r"\midrule",
    ]
    for row in rows:
        if not row:
            lines.append(r"\addlinespace[3pt]")
        else:
            assert len(row) == 10
            lines.append(" & ".join(row) + r"\\")
    return "\n".join([*lines, r"\bottomrule\end{tabular*}"])


def costs(rows):
    assert sorted(r["trial"] for r in rows) == list(TRIALS)
    data = [r["fit"] for r in rows]
    assert all(d["feedback"] == 32768 and d["peak_gib"] > 0 for d in data)
    return [
        f"{mean(d['logical_input'] for d in data) / 1e6:.2f}",
        f"{mean(d['logical_output'] for d in data) / 1e3:.1f}",
        f"{mean(d['all_seconds'] for d in data) / 3600:.3f}",
        f"{max(d['peak_gib'] for d in data):.1f}",
    ]


def times(rows, b, key, cohort):
    assert sorted(r["trial"] for r in rows) == list(TRIALS)
    measurements = []
    for r in rows:
        z = load(timing.HERE / str(b) / key / f"{r['trial']}.json")
        assert z["meta"]["order"] == cohort
        assert [a["idx"] for a in z["observations"]] == cohort
        assert r["latency"] == z["latency"] == timing.summary(z["observations"])
        measurements.append(z["latency"])
    return [f"{mean(m[k] for m in measurements):.2f}" for k in ("prompt", "tokens", "p50", "p95")]


def report(split, timed):
    final = split == "test"
    if final:
        assert verified()
    both = {b: load(expenditure.HERE / split / f"{b}.json")["methods"] for b in SIZES}
    records = []
    latency = []
    cohort = timing.cohort()[-1]
    for family, variants in FAMILIES:
        first = True
        for key, label in variants:
            if not all(len(x.get(key, [])) == len(TRIALS) for x in both.values()):
                assert not final
                continue
            if first and records:
                records.append([])
                latency.append([])
            row = [family if first else "", label]
            first = False
            records.append(row + costs(both[4][key]) + costs(both[8][key]))
            if timed:
                latency.append(row + times(both[4][key], 4, key, cohort) + times(both[8][key], 8, key, cohort))
    s = table("Task & Training", "In (M) & Out (k) & Hours & GiB", records)
    s += r"""
\caption{Cost of scored training replies. Each row uses 32,768 scores per run. We average input tokens in
millions, output tokens in thousands and hours over the three seeds. GiB is the largest peak tensor
allocation reported by PyTorch for the three main training processes. Separate memory pools and driver
allocations can increase actual usage.}
\label{tab:training-price}\end{table*}
"""
    s += r"""
\paragraph{What counts toward cost?}
Table~\ref{tab:training-price} gives each method its own copy of the cost of obtaining the required survey
or offline pool, even if several methods read the same file. We count the input to every scored reply.
Prefix caching may reduce the actual work. Training can add several passes over the same tokens. We count
the teacher's sampled outputs once, including discarded examples. Hours include the recorded survey
generation time, the training process and any supervised initialization. Linked and shuffled runs can have
different costs if their replies differ in length. Simultaneous experiments also affect elapsed time.
"""
    if final:
        record = load(DEST / "finished-training.json")["totals"]
        ctrl = record["primary"]
        extra = record["update"]
        all_runs = record["all"]
        assert (ctrl["n"], extra["n"], all_runs["n"]) == (234, 24, 258)
        s += rf"""
We also account for hardware time without charging a shared interval twice. We take the union of the
recorded training intervals separately on each H100. The 234 runs in the main study occupy {ctrl["union"] /
3600:.2f} card hours. The 24 additional fact-update runs occupy {extra["union"] / 3600:.2f} card hours.
Together they occupy {all_runs["union"] / 3600:.2f} hours compared with a sum of {all_runs["summed"] /
3600:.2f} process hours. These intervals exclude the creation of offline pools, held-out evaluation and
separate pilot checks.
"""
    if timed:
        s += "\n" + table("Task & Training", "Prompt & Reply & p50 & p95", latency)
        s += r"""
\caption{Single-turn evaluation, averaged over seeds. Prompt and reply lengths are means in tokens. Times
are the median and 95th percentile in milliseconds within each run, averaged across runs. We sample one
reply for each of 32 development cases from distinct sources, two per relation and cell. We use three
warm-up requests per policy. We request a prefix cache reset and synchronize the device before starting the
timer. Formatting, decoding, conversion and a final synchronization are included. We exclude model loading
and cache reset.}
\label{tab:latency-price}\end{table*}
"""
    (PAPER / "expense-values.tex").write_text(s)
    print(split, len([r for r in records if r]), "timing", timed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--timed", action="store_true")
    args = parser.parse_args()
    report(args.split, args.timed)
