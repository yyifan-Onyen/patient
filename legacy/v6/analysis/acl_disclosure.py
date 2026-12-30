"""Recompute R5 from each saved test-reader question, without further generation."""

import argparse
from statistics import mean

from ocd_bench import metrics
from ocd_bench.store import read_json, write_json
from patientrsi.evaluate import path
from patientrsi.protocol import ROOT, K

from .acl_stats import aggregate, read_part
from .acl_tables import BASELINES, NAMES, PRIMARY, number, row, table


def labels(record, answers):
    out = [[], []]
    mismatch = []
    for i, j in enumerate(record["replies_a"] + record["replies_b"]):
        if record["finishes"][i] != "stop" or not record["draws"][i]:
            first = second = False
        else:
            got = answers[str(j)]
            first, second = got["hidden:1"] == "YES", got["hidden:2"] == "YES"
            mismatch.append(first != second)
        out[0].append(first)
        out[1].append(second)
    return out, mismatch


def measure(split, name, protocol=PRIMARY):
    records = read_part(split, name, "core", protocol)
    full_da = metrics.da(records)
    original = metrics.family_ps(records)["R5"]
    both, single = [], [[], []]
    differences = []
    rates = {"a": [], "b": []}
    for p in sorted((path(split, name, "core") / protocol).glob("record-*.json")):
        d = read_json(p)["result"]
        for r in d["records"]:
            if r["family"] != "R5":
                continue
            votes, mismatch = labels(r, d["answers"])
            differences.extend(mismatch)
            both.append(r["ps"])
            assert [a and b for a, b in zip(*votes, strict=True)] == r["m_a"] + r["m_b"]
            for i, branch in enumerate(votes):
                single[i].append(metrics.ps(branch[:K], branch[K:], 1))
            rates["a"].extend(votes[0][:K])
            rates["b"].extend(votes[0][K:])
    assert mean(both) == original
    result = dict(
        strict=original,
        context=mean(single[0]),
        alone=mean(single[1]),
        mismatch=mean(differences),
        n_valid=len(differences),
        first_a=mean(rates["a"]),
        first_b=mean(rates["b"]),
        DA=full_da,
    )
    for key in ("context", "alone"):
        result["DA_" + key] = full_da + (result[key] - original) / 6
    return result


def report(method="paired"):
    from .acl_appendix import names

    body = []
    stats = {}
    for m in [*BASELINES, method]:
        results = [measure("test", n) for n in names(m)]
        s = aggregate(results)
        stats[m] = dict(runs=results, aggregate=s)
        body.append(row([NAMES[m], *(number(s, k) for k in ("strict", "context", "alone", "mismatch", "DA_context"))]))
    table(
        "disclosure",
        r"R5 sensitivity (\%). PS requiring both answers, including the clinician line only (Q1), "
        r"or using the reply in isolation (Q2). Disagreement is the fraction of valid replies with "
        r"different verdicts. DA$_1$ substitutes Q1 for the joint decision.",
        "lrrrrr",
        ["Patient", "Both", "Q1", "Q2", "Disagr.", r"DA$_1$"],
        body,
        space=1.8,
    )
    write_json(ROOT / "summary/disclosure.json", stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--method", default="paired")
    args = p.parse_args()
    if not args.runs:
        report(args.method)
        return
    for name in args.runs:
        protocol = "J14-standard-none" if "@" in name else PRIMARY
        print(name, {k: round(v * 100, 2) for k, v in measure(args.split, name, protocol).items() if k != "n_valid"})


if __name__ == "__main__":
    main()
