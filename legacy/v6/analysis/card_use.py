"""Does training blunt the use of the whole card, or only that of the manner?

``analysis.information`` and ``analysis.same_replies`` vary the manner on the card and keep the case. Here the case
varies and the manner stays: each of the same 24 development cases keeps its conversation and its clinician lines, but
the card is its own or that of one of three other development patients with the same symptom dimension. Everything else
is measured in the same way, so the two columns can be compared: the bits that a policy's own replies carry, and the
slope of the log likelihoods of the untrained patient's replies after training on those before.

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=7 $OCD_PY -m analysis.information sample NAME... --kinds case
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=7 $OCD_PY -m analysis.information score NAME... --kinds case
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=7 $OCD_PY -m analysis.same_replies score NAME... --kinds case --common
    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.card_use
"""

import argparse
import random
from statistics import mean

from ocd_bench import sampling
from patientrsi import evaluate
from patientrsi.protocol import SEEDS

from .acl_tables import write
from .cross import FOUR, OLD

SEED, SIDES, OTHERS = 20261230, ("a", "b"), ("other1", "other2", "other3")
KINDS = {"trained": "manner", "case": "case"}
ROWS = {
    "Untrained": [f"{OLD}/base"],
    "SFT": [f"{OLD}/sft-{s}" for s in SEEDS],
    "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
    "Vanilla GRPO": [f"{OLD}/vanilla-{s}" for s in SEEDS],
    r"\quad + KL penalty": [f"{FOUR}/kl05-{s}" for s in SEEDS],
    "Identity reward": [f"{FOUR}/balanced-{s}" for s in SEEDS],
    "Sum of two updates": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
}


def swapped(cards, pid):
    """The patient's own card and three cards of other patients with the same symptom dimension, all in its manner."""
    card = cards[pid]
    same = [q for q in sorted(cards) if q != pid and cards[q]["dimension"] == card["dimension"]]
    picked = random.Random(f"{SEED}:{pid}").sample(same, len(OTHERS))
    return {"own": card, **{o: dict(cards[q], style=card["style"]) for o, q in zip(OTHERS, picked, strict=True)}}


def rows():
    """One prompt per context, card and line. ``manner`` holds the name of the card, as in the other kinds of rows."""
    split, _ = evaluate.load_split("dev")
    personas, items = evaluate.design("dev", "persona")
    cards, seen = {}, {}
    for it in items:  # four manners per item, of which the text and the lines are the same
        pid, _ = it["patient_id"].rsplit("_", 1)
        cards.setdefault(pid, swapped(split, pid))
        seen.setdefault(it["item_id"].rsplit("_", 1)[0], dict(it, patient_id=pid))
    if len(personas) != 4 * len(cards):
        raise ValueError("every case is played in four manners")
    bank = [
        dict(it, item_id=f"{context}_{name}", patient_id=f"{it['patient_id']}_{name}")
        for context, it in seen.items()
        for name in ("own", *OTHERS)
    ]
    deck = {f"{pid}_{name}": card for pid, four in cards.items() for name, card in four.items()}
    made = sampling.patient_rows(bank, deck, "standard", 1, SIDES, SEED)
    return [dict(r, context=r["item_id"].rsplit("_", 1)[0], manner=r["item_id"].rsplit("_", 1)[1]) for r in made]


def values(full):
    """Bits, ideal observer and slope for the manner and for the case, or None while something is missing."""
    from .information import measures, summary
    from .same_replies import START, found, stored

    out = {}
    for kind, name in KINDS.items():
        try:
            got = summary(measures(stored(full, kind, "replies"), stored(full, kind, "scores")))
            slope = dict(slope=1.0, ci=[1.0, 1.0]) if full == START else found(full, kind)["untrained"]
        except (FileNotFoundError, KeyError):
            return None
        out[name] = dict(bits=got["voice"]["mean"], observer=100 * got["observer"]["mean"], slope=100 * slope["slope"])
        out[name]["ci"] = [100 * x for x in slope["ci"]]
    return out


def table(got):
    """One row per kind of policy, averaged over the seeds that are scored."""
    body = []
    for label, runs in got.items():
        cells = [
            f"${mean(r[name][k] for r in runs):.{d}f}$"
            for k, d in (("bits", 2), ("observer", 0), ("slope", 0))
            for name in KINDS.values()
        ]
        body.append(f"{label} & {len(runs)} & " + " & ".join(cells) + r" \\")
    return [
        r"\begin{table}[t]",
        r"\caption{Does training blunt the use of the manner or of the whole card (4B, $n$ runs)? For Manner, a "
        r"development case gets the four manners, and for Case, it gets its own card or one of three others with the "
        r"same symptom dimension, in the same manner and with the same conversation. Bits is what the policy's own "
        r"replies tell about which of the four cards it holds (at most 2), Observer how often an ideal observer names "
        r"the card (\%, chance 25\%), and Slope the sensitivity to the card on replies of the untrained patient "
        r"(\%, Figure~\ref{fig:same-replies}).}\label{tab:card-use}",
        r"\centering\footnotesize\setlength{\tabcolsep}{1.5pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{\textbf{Bits}} & \multicolumn{2}{c}{\textbf{Observer}} & "
        r"\multicolumn{2}{c}{\textbf{Slope}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"\textbf{Policy} & $n$ & Manner & Case & Manner & Case & Manner & Case \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    got = {}
    for label, names in ROWS.items():
        for n in names:
            if x := values(n):
                got.setdefault(label, []).append(x)
                for name, v in x.items():
                    low, high = v["ci"]
                    print(
                        f"{n:28s} {name:7s} bits {v['bits']:.2f} observer {v['observer']:.0f} "
                        f"slope {v['slope']:.0f} [{low:.0f}, {high:.0f}]"
                    )
    write("card_use", table(got))


if __name__ == "__main__":
    main()
