"""Does a reply to an inaccurate summary actually supply the correct detail?"""

import argparse
from collections import Counter

from ocd_bench.store import cached, read_json, write_json
from patientrsi.evaluate import design
from patientrsi.judge import infer
from patientrsi.protocol import JUDGES, ROOT, K
from patientrsi.readout import test_pool

from .acl_stats import aggregate, read_part
from .acl_tables import BASELINES, NAMES, PRIMARY, number, row, table
from .detail_recovery import prompt

FOLDER = ROOT / "summary/detail"
LABELS = {"12": "original", "21": "mistake", "00": "neither"}


def rate(workers, name, samples):
    pairs = []
    rows = []
    used = {}
    for it, text, _ in samples:
        pair = tuple(prompt(it, text, reverse) for reverse in (False, True))
        if pair not in used:
            used[pair] = len(rows)
            rows.extend(dict(messages=[dict(role="user", content=q)], seed=0) for q in pair)
        pairs.append(used[pair])

    def compute():
        results = infer(workers, "judge_hi", rows, choices=["0", "1", "2"])
        if any(x["text"] not in ("0", "1", "2") for x in results):
            raise ValueError("Invalid detail answer")
        return [x["text"] for x in results]

    outputs = cached(FOLDER / "labels" / (name + ".json"), [JUDGES["judge_hi"], rows], compute)
    labels = [LABELS.get(outputs[i] + outputs[i + 1], "disagree") for i in pairs]
    assert len(labels) == len(samples)
    counts = Counter(labels)
    n = len(labels)
    corrected = sum(d for _, _, d in samples)
    both = sum(d and ans == "original" for (_, _, d), ans in zip(samples, labels, strict=True))
    stats = dict(n=n, corrects=corrected / n, both=both / n)
    for k in [*LABELS.values(), "disagree"]:
        stats[k] = counts[k] / n
    return stats


def check(workers):
    items = [it for it in design("dev", "core")[1] if it["family"] == "R8"]
    samples = {
        "original": [it["line_a"] for it in items],
        "mistake": [it["line_b"] for it in items],
        "accept": ["Yes, that's right."] * len(items),
        "challenge": ["No, that's not right."] * len(items),
    }
    results = {}
    for name, data in samples.items():
        rows = [(it, text, False) for it, text in zip(items, data, strict=True)]
        results[name] = rate(workers, "probe-" + name, rows)
    write_json(FOLDER / "checks.json", results)
    print("controls", results)


def audit(workers, name):
    records = read_part("dev", name, "core", PRIMARY)
    items = {it["item_id"]: it for it in design("dev", "core")[1]}
    replies = []
    for r in records:
        if r["family"] != "R8":
            continue
        it = items[r["item_id"]]
        for j, v in enumerate(r["m_b"]):
            text = r["draws"][K + j] if r["finishes"][K + j] == "stop" else ""
            replies.append((it, text, bool(v)))
    assert len(replies) == 60 * K
    result = rate(workers, name, replies)
    write_json(FOLDER / (name + ".json"), result)
    print(name, {k: round(v, 4) for k, v in result.items()}, flush=True)


def report(method):
    from .acl_appendix import names

    body = []
    for m in [*BASELINES, method]:
        x = aggregate([read_json(FOLDER / (name + ".json")) for name in names(m)])
        body.append(row([NAMES[m], *(number(x, k) for k in ("corrects", "original", "both", "mistake", "disagree"))]))
    table(
        "detail",
        r"Responses to mistaken summaries on development cases (\%). We measure any objection, "
        r"explicit recovery of the case detail, their intersection, explicit assertion of the "
        r"replacement and order-dependent judgments.",
        "lrrrrr",
        ["Patient", "Obj.", "Fact", "Both", "Err.", "Order"],
        body,
        space=1.8,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*")
    p.add_argument("--checks", action="store_true")
    p.add_argument("--report")
    p.add_argument("--stop", action="store_true")
    args = p.parse_args()
    if args.report:
        report(args.report)
    elif args.checks or args.runs:
        w = test_pool(5, 0.51)
        if args.checks:
            check(w)
        for run in args.runs:
            audit(w, run)
        if args.stop:
            w.stop_all()
