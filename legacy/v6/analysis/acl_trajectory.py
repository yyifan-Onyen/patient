"""Inspect on-policy samples. Do not interpret these moving training items as held-out curves."""

import argparse
from collections import Counter
from statistics import mean

from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, NULL
from ocd_bench.store import read_json, write_json
from patientrsi.protocol import BATCH, PAIRS, ROOT, STEPS, K

from .acl_diagnostics import raw_signal
from .acl_stats import text_stats


def read_steps(run):
    groups = []
    for idx in range(STEPS):
        f = run / "draws" / f"{idx:03}.json"
        if not f.exists():
            break
        step = read_json(f)
        assert len(step["replies"]) == len(step["reward"]) == BATCH
        assert len(step["records"]) == PAIRS
        pairs = []
        for r in step["records"]:
            ids = r["replies_a"] + r["replies_b"]
            batch = [step["replies"][i] for i in ids]
            assert [(d["item_id"], d["side"], d["k"]) for d in batch] == [
                (r["item_id"], s, k) for s in "ab" for k in range(K)
            ]
            pairs.append(
                dict(
                    r,
                    draws=[d["text"] for d in batch],
                    assigned=[step["reward"][i] for i in ids],
                    tokens=sum(d["tokens"] for d in batch),
                )
            )
        groups.append(pairs)
    assert len({r["item_id"] for g in groups for r in g}) == PAIRS * len(groups)
    return groups


def rates(rows):
    result = {}
    for family in FAMILIES:
        rr = [x for x in rows if x["family"] == family]
        if not rr:
            continue
        one = dict(n=len(rr), ps=mean(x["ps"] for x in rr))
        for side in ("a", "b"):
            texts = [t for x in rr for t in (x["draws"][:K] if side == "a" else x["draws"][K:])]
            one[side] = dict(
                mean=mean(v for x in rr for v in x["m_" + side]),
                top_share=Counter(texts).most_common(1)[0][1] / len(texts),
                n=len(texts),
            )
        result[family] = one
    return result


def analyze(name, interval):
    groups = read_steps(ROOT / name)
    method = read_json(ROOT / name / "spec.json")["result"]["method"]
    output = []
    for i in range(interval, len(groups) + 1, interval):
        rows = [r for g in groups[i - interval : i] for r in g]
        count = Counter(r["family"] for r in rows)
        if any(count[f] == 0 for f in FAMILIES):
            raise ValueError("Use a wider reporting interval")
        result = dict(
            end=i,
            samples=i * BATCH,
            families=count,
            tokens=sum(x["tokens"] for x in rows),
            ps=metrics.da(rows),
            F=1 - mean(v for x in rows for v in x["faithful"]),
            controls=count[NULL],
            sides=rates(rows),
            signal=raw_signal(rows, method),
            **text_stats(rows),
        )
        output.append(result)
    if len(groups) == STEPS:
        assert sum(d["samples"] > 0 for d in output) == STEPS // interval
        write_json(ROOT / "summary/trajectory" / f"{name}-{interval}.json", output)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--interval", type=int, default=25, choices=[5, 25, 125])
    args = p.parse_args()
    print("Policy  Step  Replies  Train-DA  F  Distinct  Copy  Words  Varying-raw  Varying-assigned")
    for name in args.names:
        for d in analyze(name, args.interval):
            keys = ["ps", "F", "distinct", "copy", "words"]
            values = [d[k] for k in keys] + [d["signal"][k] for k in ("active", "active_after")]
            print(name, d["end"], d["samples"], *(f"{v:.3f}" for v in values))


if __name__ == "__main__":
    main()
