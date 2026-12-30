"""Independent reconstruction of every budget in the follow-up check."""

import argparse
import itertools
from collections import defaultdict

import numpy as np

from . import cap_priority as g
from . import priority_probe as study
from .assessment import identity
from .freeze import commit, hashof, load

w = study.w
PATH = study.HERE / "results.json"
PAPER = study.n.PAPER
INPUTS = dict(main="Notes", paraphrase="Reworded", dialogue="Dialogue", prose="Prose")


def permitted(h, old, proposal, edges, extra, kind):
    """Priority zero. Only records returned by a local procedure are visible."""
    if old == proposal:
        assert not edges and not extra
        return g.Gate(0, 0, old)
    cost = len(edges)
    if any(z == p for z, p in edges.items()):
        assert not extra
        return g.Gate(cost, cost, old)
    risk = {z: p for z, p, x in study.threatens(h, dict(plain=old, transposed=proposal), edges)}
    assert set(extra) == set(risk) and all(extra[k]["plain"] == p for k, p in risk.items())
    if kind == "word":
        guard = bool(risk)
    elif kind == "pair":
        guard = any(z in record["words"] for z, record in extra.items())
    else:
        assert kind == "proposed"
        guard = any(record["transposed"] == z for z, record in extra.items())
    return g.Gate(cost, cost, old if guard else proposal)


def predictions(b, arm, stamp, prior):
    path = study.output(b, arm)
    data = load(path)
    req, meta, sources = study.assemble(b, arm, stamp)
    study.verify(data, req, meta)
    extra = defaultdict(dict)
    for (c, i, alt, old, h), p in zip(req, data["answers"], strict=True):
        assert old == p["plain"] and alt not in extra[c, i] and alt in h.candidates()
        extra[c, i][alt] = p
    results = {}
    for c, triples in sources.items():
        code = f"{b}-{arm}-{c}"
        refs = prior["results"][code]
        truth = [r["target"] for r in w.inputs("test", c)[0][::2]]
        old = [r["plain"] for _, r, _ in triples]
        proposal = [r["transposed"] for _, r, _ in triples]
        full = [g.Gate(len(z), len(z), w.select(r, z)) for _, r, z in triples]
        first, _, spend = g.replay(old, proposal, full, truth)
        ends = {}
        main = {}
        for mode in study.LEVELS:
            conditional = [
                permitted(h, r["plain"], r["transposed"], z, extra[c, i], mode) for i, (h, r, z) in enumerate(triples)
            ]
            ends[mode] = {i for i, dec in enumerate(conditional) if dec.prediction != old[i]}
            joint, hit, tokens = g.replay(old, proposal, conditional, truth)
            obs = g.record(joint, hit, tokens)
            assert obs["losses"] == 0 and np.array_equal(tokens, spend)
            if mode == "word":
                assert all(value == refs["0"][k] for k, value in obs.items())
            obs.update(
                gains=int((joint[-1] & ~first[-1]).sum()),
                loss=int((first[-1] & ~joint[-1]).sum()),
                changed=len(ends[mode]),
            )
            main[mode] = obs
        assert ends["word"] <= ends["pair"] <= ends["proposed"]
        results[code] = main
        print(
            code,
            "base full",
            int(first[-1].sum()),
            "loss, gain",
            [(k, r["loss"], r["gains"]) for k, r in main.items()],
            flush=True,
        )
    usage = {k: data[k] for k in ("first", "second")}
    usage.update(queries=len(req), file=identity(str(path)), requests=meta["requests"])
    return results, usage


def inspect():
    stats = load(study.n.ROOT / "comparison.json")
    prior = load(study.n.ROOT / "priority.json")
    assert prior["source"] == hashof(stats)
    return stats, prior


def report(sizes):
    stamp = study.check()
    _, prior = inspect()
    rows, cost = {}, {}
    for b, arm in itertools.product(sizes, w.PARTITIONS):
        out, usage = predictions(b, arm, stamp, prior)
        rows.update(out)
        cost[f"{b}-{arm}"] = usage
    if list(sizes) == list(w.SIZES):
        doc = dict(plan=stamp, code=identity(__file__), prior=hashof(prior), rows=rows, cost=cost)
        commit(PATH, doc)
        print("stored", hashof(doc), flush=True)


def display():
    a, p = inspect()
    d = load(PATH)
    assert d["prior"] == hashof(p) and d["plan"] == study.check() and d["code"] == identity(__file__)
    assert set(d["rows"]) == set(a["results"]) == set(p["results"])
    text = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrrrrrr@{}}\toprule",
        r"&&& \multicolumn{5}{c}{Base and protected edit} & \multicolumn{2}{c}{Cap 8} & "
        r"\multicolumn{3}{c}{Priority at cap 64}\\",
        r"\cmidrule(lr){4-8}\cmidrule(lr){9-10}\cmidrule(l){11-13}",
        r"Size & Reader & Input & Raw & Gain & Profile gain (95\%) & Word & Extra & Wait & Local & "
        r"One & Two & Edit\\\midrule",
    ]
    for b, arm in itertools.product(w.SIZES, w.PARTITIONS):
        for j, c in enumerate(w.CONDITIONS):
            code = f"{b}-{arm}-{c}"
            r = a["results"][code]
            orig = p["results"][code]
            result = d["rows"][code]
            base = r["raw"]
            end = r["final"]
            assert end == orig["original"]["solved"][-1]
            assert orig["0"]["solved"] == result["word"]["solved"]
            ci = r["effects"]
            assert ci["degraded"] == 0
            band = "${:.2f}\\;[{:.2f},{:.2f}]$".format(*tuple(100 * ci[k] for k in ("delta", "lo", "hi")))
            row = [
                f"{b}B" if not j else "",
                ("Base" if arm == "frozen" else "Fit") if not j else "",
                INPUTS[c],
                str(base),
                str(end - base),
                band,
                "$%+.2f$" % (100 * r["per_word"]),
                "%.2f" % (r["extra"] / (2 * r["n"])),
            ]
            row += [str(orig[v]["solved"][8] - base) for v in ("64", "original")]
            row += [str(result[k]["solved"][-1] - base) for k in study.LEVELS]
            text.append(" & ".join(row) + r"\\")
        text.append(r"\addlinespace[3pt]")
    text[-1] = r"\bottomrule\end{tabular*}"
    text += [
        r"\caption{Held-out verification under increasing budgets. "
        "Raw counts episodes solved by the frozen reader (Base) or its first vanilla recall run (Fit). "
        "Gain counts additional successes after the full preservation check. Profile gain averages changes "
        "first within profile, with pointwise 95\\% bootstrap intervals in points. Word is the change in "
        "single-history accuracy in points. Extra counts witness inputs per history. All five rightmost columns "
        "report additional episodes over Raw. Wait uses a common threshold. Local uses the actual witness count. "
        "One, Two and Edit protect lower-cost predictions using the old word, its two candidates, "
        "or the proposed edit at the other input.}",
        r"\label{tab:nested}\end{table*}",
    ]
    summary = {k: [sum(s[k][v] for s in d["rows"].values()) for v in ("gains", "loss")] for k in study.LEVELS}
    print("gain loss vs full", summary)
    count = sum(r["queries"] for r in d["cost"].values())
    cost = [sum(r[k]["tokens"] for r in d["cost"].values()) for k in ("first", "second")]
    print("lookahead", count, cost)
    run = [
        f"{k} preserves {u} additional successes and forgoes {v}"
        for k, (u, v) in zip(("One", "Two", "Edit"), summary.values(), strict=True)
    ]
    text.extend(
        [
            r"\paragraph{What early acceptance costs.}",
            "Across 12,124 episode--reader observations we found one reversal between successive integer caps "
            "under the original rule. No reversal occurred under the synchronized or priority rules. "
            "At the highest cap, relative to the original check, "
            + ", ".join(run[:-1])
            + ", and "
            + run[-1]
            + ". The same sources recur across comparisons.",
            f"To measure the latter two refinements we replayed {count:,} histories. The first readings used "
            f"{cost[0]:,} prompt tokens counting subword prefixes. A second exchange used {cost[1]:,} more. "
            "Two can reuse the witness prompts if they retain two candidate scores. Edit needs another "
            "reading of the modified history. These costs are separate from the cap on counterpart histories.",
        ]
    )
    (PAPER / "cap-results.tex").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("report", "table"))
    cli.add_argument("--sizes", type=int, nargs="+", choices=(4, 8), default=w.SIZES)
    args = cli.parse_args()
    if args.mode == "report":
        report(args.sizes)
    else:
        display()
