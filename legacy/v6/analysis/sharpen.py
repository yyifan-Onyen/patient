"""Is the lost voice only a sharper sampling distribution?

GRPO makes a policy repeat itself. A low sampling temperature does the same to the untrained patient without changing
what it has learned. If sharpening alone hid the manner, the untrained patient would lose it too at a temperature at
which it repeats itself as much as Vanilla GRPO. Only the temperature differs from the evaluation, on development cases.

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=4 $OCD_PY -m analysis.sharpen --fraction 0.15
"""

import argparse
import json
from statistics import mean

from ocd_bench.store import cached
from patientrsi import evaluate
from patientrsi.protocol import BASE, EVAL, ROOT, SEEDS, K

from .acl_tables import write
from .classifier import interval, load, score

TEMPERATURES = (0.1, 0.3, 1.0)


def distinct(texts):
    """Mean number of different replies among the K draws of one clinician line."""
    return mean(len(set(texts[i : i + K])) for i in range(0, len(texts), K))


def sample(engine, temperature):
    setting = dict(EVAL, temperature=temperature)
    cards, bank = evaluate.design("dev", "core")
    rows = evaluate.prompts(cards, bank, "base", "core")

    def compute():
        before, evaluate.EVAL = evaluate.EVAL, setting
        try:
            return [o["text"] for o in engine().generate(rows, "base")]
        finally:
            evaluate.EVAL = before

    texts = cached(ROOT / "sharpen" / f"dev-{temperature}.json", [BASE, setting, rows], compute)
    owner = {it["item_id"]: it["patient_id"] for it in bank}
    replies = [dict(text=t, patient=owner[r["item_id"]]) for t, r in zip(texts, rows, strict=True)]
    return replies, {p: cards[p]["style"] for p in set(owner.values())}


def table(rows):
    """``rows``: label, then the entry of the summary."""
    return [
        r"\begin{table}[t]",
        r"\caption{Does sharper sampling hide the manner? 4B patients on 60 development cases. Different counts the "
        rf"different replies among {K} draws for one clinician line. Classifier is the accuracy for the manner (\%), "
        r"with 95\% intervals over patients. $T$ is the sampling temperature, 0.7 in the evaluation.}",
        r"\label{tab:sharpen}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}",
        r"\toprule",
        r"\textbf{Policy} & \textbf{Different} & \textbf{Classifier} & \textbf{95\% CI} \\",
        r"\midrule",
        *(
            rf"{label} & ${x['distinct']:.1f}$ & ${x['classifier']:.1f}$ & $[{x['ci'][0]:.1f},{x['ci'][1]:.1f}]$ \\"
            for label, x in rows
        ),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fraction", type=float, default=0.15)
    p.add_argument("--table", action="store_true", help="only write the table from the stored summary")
    args = p.parse_args()
    if args.table:
        got = json.loads((ROOT / "sharpen" / "summary.json").read_text())
        rows = [(f"Untrained, $T={t}$", got[f"untrained, temperature {t}"]) for t in (0.1, 0.3, 0.7, 1.0)]
        rows += [(f"Vanilla GRPO, seed {i}", got[f"Vanilla GRPO {s}"]) for i, s in enumerate(SEEDS, 1)]
        return write("sharpen", table(rows))
    built = []

    def engine():
        built or built.append(evaluate.Generator(args.fraction))
        return built[0]

    out = {}

    def report(tag, replies, style):
        texts = [r["text"] for r in replies]
        s = interval(list(score(replies, style).values()))
        words = mean(len(t.split()) for t in texts)
        out[tag] = dict(classifier=s["mean"], ci=s["ci"], distinct=distinct(texts), words=words)
        print(f"{tag:28s} classifier {s['mean']:.1f} [{s['ci'][0]:.1f}, {s['ci'][1]:.1f}]  ", end="")
        print(f"different replies in {K}: {out[tag]['distinct']:.2f}  words {words:.1f}", flush=True)

    for t in TEMPERATURES:
        report(f"untrained, temperature {t}", *sample(engine, t))
    report(f"untrained, temperature {EVAL['temperature']}", *load("acl21/base", "dev"))
    for s in SEEDS:
        report(f"Vanilla GRPO {s}", *load(f"acl21/vanilla-{s}", "dev"))
    (ROOT / "sharpen" / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
