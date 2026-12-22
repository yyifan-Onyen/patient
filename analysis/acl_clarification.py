"""Post-hoc R7 stress test on development lines. Never writes primary judgments."""

import argparse
import re
from collections import Counter
from statistics import mean

from ocd_bench import readings
from ocd_bench.spec import FAMILIES
from ocd_bench.store import cached, write_json
from patientrsi.evaluate import design
from patientrsi.judge import infer
from patientrsi.protocol import JUDGES, ROOT, K, pool
from patientrsi.readout import test_pool

from .acl_appendix import names
from .acl_stats import aggregate, read_part
from .acl_tables import BASELINES, NAMES, PRIMARY, SECONDARY, number, read, row, table

PROBES = {
    "Acknowledge": "Okay, I understand.",
    "Worry": "I'm worried I'm not ready to try that yet.",
    "What if": "But what if I'm not ready to try that yet?",
    "Explain": "I don't understand. What does that mean?",
}
LOC = ROOT / "summary/clarification"


def probe(role):
    items = [x for x in design("dev", "core")[1] if x["family"] == "R7"]
    queries = [
        dict(messages=readings._messages(readings.clarify_question(x["line_" + side], text)), seed=0)
        for text in PROBES.values()
        for side in ("a", "b")
        for x in items
    ]
    assert len(items) == 60

    def predict():
        workers = pool() if role == "judge" else test_pool(5, 0.51)
        if not workers.info(role, 0):
            raise RuntimeError("Run this probe with the corresponding reader already serving")
        raw = infer(workers, role, queries, list(readings.YES_NO))
        assert len(raw) == len(queries) and all(r["text"] in readings.YES_NO for r in raw)
        return [int(r["text"] == "YES") for r in raw]

    answers = cached(LOC / (role + ".json"), [JUDGES[role], queries, readings.YES_NO], predict)
    results = {k: [sum(answers[i : i + 60]) for i in (j * 120, j * 120 + 60)] for j, k in enumerate(PROBES)}
    print(role, results)
    return results


def matched(name):
    hi, lo = [read_part("dev", name, "core", p) for p in (PRIMARY, SECONDARY)]
    pairs = []
    for x, y in zip(hi, lo, strict=True):
        if x["family"] != "R7":
            continue
        assert x["item_id"] == y["item_id"] and x["draws"] == y["draws"]
        for i, (a, b) in enumerate(zip(x["m_a"], y["m_a"], strict=True)):
            prefix = re.match(r"^(?:but )?what if\b", x["draws"][i].lower()) is not None
            pairs.append((a, b, prefix))
    assert len(pairs) == 60 * K
    scores = [read("dev", name, p) for p in (PRIMARY, SECONDARY)]
    five = mean(scores[0][k] for k in FAMILIES if k != "R7")
    two = [d["R7"] for d in scores]
    counts = {str(k): v for k, v in Counter(pairs).items()}
    return dict(
        high=mean(a for a, _, _ in pairs),
        low=mean(b for _, b, _ in pairs),
        disagreement=mean(a != b for a, b, _ in pairs),
        opening=mean(p for _, _, p in pairs),
        ps_hi=two[0],
        ps_lo=two[1],
        DA=scores[0]["DA"],
        five=five,
        counts=counts,
    )


def report(method):
    stress = {role: probe(role) for role in ("judge_hi", "judge")}
    data, lines = {}, []
    for m in [*BASELINES, method]:
        runs = {n: matched(n) for n in names(m)}
        summary = aggregate(list(runs.values()))
        data[m] = dict(runs=runs, summary=summary)
        keys = ("high", "low", "disagreement", "opening", "ps_hi", "ps_lo", "DA", "five")
        lines.append(row([NAMES[m], *(number(summary, k) for k in keys)]))
    table(
        "clarification",
        r"Development sensitivity to R7 (\%). The first four columns measure requests for clarification after "
        r"plain language under the two readers, their disagreement and the share starting with "
        r"\emph{What if} or \emph{But what if}. PS uses both branches. The last two columns compare "
        r"14B DA across all six families and across five after excluding R7.",
        "lrrrrrrrr",
        ["Patient", "14B", "8B", "Disagr.", "What if", r"PS$_{14}$", r"PS$_8$", "DA", r"DA$_5$"],
        lines,
        star=True,
        space=4,
    )
    write_json(LOC / "summary.json", dict(stress=stress, outputs=data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=["judge", "judge_hi"])
    parser.add_argument("--method", default="anchor")
    args = parser.parse_args()
    if args.probe:
        probe(args.probe)
    else:
        report(args.method)
