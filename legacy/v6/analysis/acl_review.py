"""Read-only dev/test summaries. Write separate artifacts for each reader and amount of coverage."""

import argparse
from statistics import mean

from ocd_bench import metrics
from ocd_bench.store import read_json, write_json
from patientrsi.protocol import ROOT

from .acl_diagnostics import error_counts
from .acl_stats import eta, read_part, summary


def thresholds(protocol):
    core, slots = [read_part("dev", "base", s, protocol) for s in ("core", "slots")]
    return eta(core, slots)


def review(split, name, protocol, coverage="core", value=None):
    if value is None:
        value = thresholds(protocol)
    core = read_part(split, name, "core", protocol)
    slots = read_part(split, name, "slots", protocol) if coverage == "full" else []
    out = summary(core, value, slots, split)
    rejects = set(read_json(ROOT / "bank-audit.json")[split]["excluded"])
    filtered = [r for r in core + slots if r["item_id"] not in rejects]
    out["DA_screened"] = metrics.da(filtered)
    out["OR_screened"] = metrics.over_reaction(filtered, value)
    out["threshold"] = value
    out["errors"] = error_counts(core)
    out["n_cases"] = len(out["per_patient"])
    out["n_pairs"] = len(core + slots)
    out["n_eligible"] = len(filtered)
    out["n_draws"] = sum(len(r["draws"]) for r in core + slots)
    flags = [ok for r in core for ok in r["faithful"]]
    if flags:
        out["F_core"] = 1 - mean(flags)
    write_json(ROOT / "summary" / split / protocol / coverage / f"{name}.json", out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--coverage", choices=["core", "full"], default="core")
    p.add_argument("--protocol", required=True)
    args = p.parse_args()
    threshold = thresholds(args.protocol)
    print("Threshold", threshold)
    keys = ["DA", "R1", "R4", "R5", "R6", "R7", "R8", "OR", "F", "distinct", "copy", "DA_screened"]
    if args.coverage == "full":
        keys.extend(["redraw", "rephrase", "OR_slot"])
    print("model", *keys)
    for name in args.names:
        out = review(args.split, name, args.protocol, args.coverage, threshold)
        print(name, *["NA" if out[k] is None else round(out[k] * (1 if k == "distinct" else 100), 2) for k in keys])


if __name__ == "__main__":
    main()
