"""Development-only interventions on identical final weights and matched draw positions."""

import argparse

from ocd_bench.store import write_json
from patientrsi.evaluate import DEV_ATTENUATION, DEV_PROMPT, identity
from patientrsi.protocol import ROOT, SEEDS

from .acl_stats import aggregate, paired
from .acl_tables import NAMES, PRIMARY, fmt, number, read, row, table
from .acl_verify import verify

CONDITIONS = {"Standard": "", "Rules": DEV_PROMPT, "Reduced": DEV_ATTENUATION}


def report(method, seeds):
    runs, lines = {}, []
    for model in ("vanilla", method):
        runs[model] = {}
        for condition, variant in CONDITIONS.items():
            readings = []
            for seed in seeds:
                name = f"{model}-{seed}"
                other = variant + name
                assert (identity(name) == identity(other)) == (variant != DEV_ATTENUATION)
                verify("dev", other)
                result = read("dev", other, PRIMARY)
                assert read("dev", "base", PRIMARY)["threshold"] == result["threshold"] and result["n_draws"] == 6720
                readings.append(result)
            scores = [r["per_patient"] for r in readings]
            stats = aggregate(readings)
            delta = paired(scores, runs[model]["Standard"]["scores"]) if variant else None
            runs[model][condition] = dict(scores=scores, stats=stats, delta=delta)
            cells = [NAMES[model], condition, number(stats, "DA"), fmt(delta["delta"], signed=True) if delta else "--"]
            values = [number(stats, k) for k in ("R5", "R7", "OR", "F", "distinct", "copy")]
            lines.append(row(cells + values + [f"{stats['words']['mean']:.1f}"]))
            print(model, condition, delta)
    differences = {c: paired(runs[method][c]["scores"], runs["vanilla"][c]["scores"]) for c in CONDITIONS}
    print("Paired learning minus single-prompt learning", differences)
    write_json(ROOT / "summary/instructions.json", dict(runs=runs, seeds=seeds, differences=differences))
    table(
        "instructions",
        r"Exploratory interventions on 60 development cases averaged over seeds "
        + ", ".join(str(s) for s in seeds)
        + r". Rules adds the six instructions used by the 4B rules baseline. Reduced multiplies the adapter "
        r"contribution by $7/8$ at inference. $\Delta$ is the change from the standard setting in DA points.",
        "llrrrrrrrrr",
        ["Patient", "Setting", "DA", r"$\Delta$", "R5", "R7", "OR", "F", "Dist.", "Copy", "Words"],
        lines,
        star=True,
        space=3.3,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="anchor", choices=("anchor",))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS[::2])
    args = parser.parse_args()
    if len(set(args.seeds)) < 2 or len(args.seeds) != len(set(args.seeds)):
        raise ValueError("At least two distinct matched training seeds are required.")
    report(args.method, args.seeds)
