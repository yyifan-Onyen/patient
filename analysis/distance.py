"""How far does a policy move from the untrained one, and does the distance decide whether it keeps the voice?

The stored likelihoods of ``analysis.information`` and ``analysis.same_replies`` give both directions of the divergence,
in nats per reply and at the reply's own prompt (24 development cases, trained manners, 4B):

    out     KL(policy || untrained), over the replies of the policy. This is what the penalty of GRPO holds down.
    back    KL(untrained || policy), over the replies of the untrained policy.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.distance
"""

import argparse
import json
from statistics import mean

from patientrsi.protocol import SEEDS

from .acl_tables import write
from .cross import FOUR, OLD, load
from .information import measures, summary
from .same_replies import FOLDER, START, found, stem, stored

KIND = "trained"
ROWS = {
    "Vanilla GRPO": [f"{OLD}/vanilla-{s}" for s in SEEDS],
    r"\quad after 50 updates": [f"{OLD}/vanilla-{s}@50" for s in SEEDS],
    r"\quad KL, $\lambda=0.01$": [f"{FOUR}/kl01-{s}" for s in SEEDS],
    r"\quad KL, $\lambda=0.02$": [f"{FOUR}/kl02-{s}" for s in SEEDS],
    r"\quad KL, $\lambda=0.05$": [f"{FOUR}/kl05-{s}" for s in SEEDS],
    r"\quad listener, $\gamma=0.3$": [f"{FOUR}/listen03-{s}" for s in SEEDS],
    r"\quad listener, $\gamma=1$": [f"{FOUR}/listen1-{s}" for s in SEEDS],
    r"\quad listener, $\gamma=3$": [f"{FOUR}/listen3-{s}" for s in SEEDS],
    r"\quad shuffled rewards": [f"{FOUR}/shuffled-{s}" for s in SEEDS],
    "SFT": [f"{OLD}/sft-{s}" for s in SEEDS],
    "SFT on full rewards": [f"{FOUR}/chosen-{s}" for s in SEEDS],
    r"\quad second round": [f"{FOUR}/chosen2-{s}" for s in SEEDS],
    "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
    "Identity reward": [f"{FOUR}/balanced-{s}" for s in SEEDS],
    "Sum of two updates": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
}


def own(replies, scores):
    """Log likelihood of every reply at its own prompt."""
    return [s[f"{r['manner']}|{r['side']}"] for r, s in zip(replies, scores, strict=True)]


def divergence(replies, by_writer, by_other):
    """KL(writer || other) in nats per reply, from the writer's replies."""
    return mean(a - b for a, b in zip(own(replies, by_writer), own(replies, by_other), strict=True))


def crossed(speaker, judge):
    path = FOLDER / f"{stem(speaker)}--by--{stem(judge)}-{KIND}.json"
    return json.loads(path.read_text())["result"] if path.exists() else None


def values(full):
    """What is known of one run, or None as long as a part of it is not scored."""
    out, back = crossed(full, START), crossed(START, full)
    if out is None or back is None:
        return None
    replies, scores = stored(full, KIND, "replies"), stored(full, KIND, "scores")
    run, name = full.split("/")
    read = load(run, name, "dev")
    return dict(
        out=divergence(replies, scores, out),
        back=divergence(stored(START, KIND, "replies"), stored(START, KIND, "scores"), back),
        bits=summary(measures(replies, scores))["voice"]["mean"],
        slope=100 * found(full, KIND)["untrained"]["slope"],
        DA=100 * read["DA"],
        manner=100 * read["manner"],
    )


DIGITS = dict(DA=1, out=0, back=0, bits=2, slope=0, manner=1)


def table(got):
    """One line per kind of run. A kind shows the seeds that are scored and says how many there are."""
    body = [
        rf"{label} & {len(v)} & " + " & ".join(f"${mean(x[k] for x in v):.{d}f}$" for k, d in DIGITS.items()) + r" \\"
        for label, v in got.items()
        if v
    ]
    return [
        r"\begin{table}[t]",
        r"\caption{Distance from the untrained patient and what is left of the manner, 4B, trained manners. Out is "
        r"$\mathrm{KL}(\pi\,\|\,\pi_0)$ on replies of the policy, which the penalty holds down, and Back is "
        r"$\mathrm{KL}(\pi_0\,\|\,\pi)$ on untrained replies, both in nats per reply on 24 development cases. Bits "
        r"is the information about the manner (Table~\ref{tab:information}), and Slope the share of the margin between "
        r"manners that is kept (\%, Figure~\ref{fig:same-replies}). DA and Man.\ (recognition by Qwen3-14B, 41.9 "
        r"before training) are read on 60 development cases (\%).}\label{tab:distance}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Policy} & Runs & DA & Out & Back & Bits & Slope & Man. \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    got = {label: [x for n in names if (x := values(n))] for label, names in ROWS.items()}
    for label, found_ in got.items():
        for x in found_:
            print(f"{label:28s}", {k: round(v, 2) for k, v in x.items()})
    write("distance", table(got))


if __name__ == "__main__":
    main()
