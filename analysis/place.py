"""Why does repeating the manner help: because it is near the reply, because it is repeated, or because of any new text?

The sentence of ``analysis.remind`` goes to three places: the end of the system prompt (right after the description on
the card), the first clinician turn, or the last one. Two more sentences stand in the last turn: one that repeats the
life of the patient instead of the manner, and one that only points back to the card. Same adapters, cases, lines and
draws in every condition, with the four manners that no policy saw in training. The text classifier reads the replies.

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.place generate --fraction 0.17
    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.place report
"""

import argparse
from statistics import mean

from ocd_bench.store import read_json, write_json
from patientrsi import evaluate
from patientrsi.protocol import CONFIG, ROOT, SEEDS

from . import unseen
from .acl_stats import paired
from .acl_tables import write
from .cross import EIGHT, FOUR, RUNS
from .remind import NOTE, SOURCE

LIFE = "(Stay in your everyday life: {})"
POINTER = "(Stay in the conversation style on your case card.)"
# Condition -> (which message gets the sentence, which sentence).
PLACES = {
    "plain": None,
    "system": (0, "manner"),
    "first": (1, "manner"),
    "last": (-1, "manner"),
    "life": (-1, "life"),
    "pointer": (-1, "pointer"),
}
NAMES = (f"remindzero-{SEEDS[0]}", *(f"remind-{s}" for s in SEEDS))  # adapters of the untrained and trained policies
FILE = ROOT / "unseen" / "places.json"


def put(row, place, manner, life):
    """The prompt of ``row`` with the sentence of this condition."""
    if PLACES[place] is None:
        return row
    at, kind = PLACES[place]
    text = {"manner": NOTE.format(manner), "life": LIFE.format(life), "pointer": POINTER}[kind]
    messages = [dict(m) for m in row["messages"]]
    if messages[at]["role"] != ("system" if at == 0 else "user"):
        raise ValueError("The sentence goes to the system prompt or to a clinician turn")
    messages[at]["content"] += f"\n\n{text}"
    return dict(row, messages=messages)


def design():
    """Rows of the design with new manners (``analysis.unseen``), their description, and the life on the card."""
    cards, bank = evaluate.design("dev", "persona")
    owner = {it["item_id"]: it["patient_id"] for it in bank}
    rows = unseen.swap(evaluate.prompts(cards, bank, "base", "persona"))
    return [(r, unseen.NEW[r["manner"]], cards[owner[r["item_id"]]]["profile"]["life"]) for r in rows]


def stored(name, place):
    """Replies that exist already: without a sentence from ``analysis.unseen``, in the last turn from the reminder."""
    if place == "last":
        return ROOT / "unseen" / f"{name}.json"
    plain = "base" if name.startswith("remindzero") else name.replace("remind", "vanilla")
    return RUNS / SOURCE[CONFIG["run"]] / "unseen" / f"{plain}.json"


def generate(engine):
    rows, jobs = design(), {}
    for place in PLACES:
        for name in NAMES:
            asked = [put(r, place, text, life) for r, text, life in rows]
            if place in ("plain", "last"):
                got = read_json(stored(name, place))["result"]
            else:
                got = unseen.sample(lambda: engine, name, asked, f"-{place}")
            jobs[name, place] = [unseen.reply(r, r["manner"], t) for r, t in zip(asked, got, strict=True)]
            print(name, place, len(got), flush=True)
    found = unseen.recognize_all([(x, list(unseen.NEW)) for x in jobs.values()])
    write_json(FILE, {"/".join(k): v for k, v in zip(jobs, found, strict=True)})


def report():
    """Mean accuracy per condition, and what each adds to the plain prompt (patient-paired, over three seeds)."""
    got, out = read_json(FILE), {}
    for label, names in (("untrained", NAMES[:1]), ("Vanilla GRPO", NAMES[1:])):
        for place in PLACES:
            by, plain = ([got[f"{n}/{x}"] for n in names] for x in (place, "plain"))
            seeds, gain = [100 * mean(x.values()) for x in by], paired(by, plain)
            out[f"{label}/{place}"] = dict(mean=mean(seeds), seeds=seeds, gain=gain)
            low, high = (100 * v for v in gain["ci"])
            print(
                f"{label:13s} {place:8s} {mean(seeds):5.1f}  ({', '.join(f'{x:.1f}' for x in seeds)})"
                f"  {100 * gain['delta']:+.1f} [{low:+.1f}, {high:+.1f}]"
            )
    write_json(ROOT / "unseen" / "places-summary.json", out)
    paths = {"Qwen3-4B": FOUR, "Qwen3-8B": EIGHT}
    paths = {size: RUNS / run / "unseen" / "places-summary.json" for size, run in paths.items()}
    write("places", table({size: read_json(f) for size, f in paths.items() if f.exists()}))


ROWS = {
    "plain": "No sentence",
    "system": "Manner, end of system prompt",
    "first": "Manner, first clinician turn",
    "last": "Manner, last clinician turn",
    "life": "Life, last clinician turn",
    "pointer": "Pointer, last clinician turn",
}


def table(got):
    """``got``: size -> what ``report`` stores. A size appears once it is sampled."""
    body = []
    for size, x in got.items():
        body += [r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{size}}}}} \\"]
        for place, label in ROWS.items():
            cells = [f"{x[f'untrained/{place}']['mean']:.1f}", f"{x[f'Vanilla GRPO/{place}']['mean']:.1f}"]
            gain = x[f"Vanilla GRPO/{place}"]["gain"]
            low, high = (100 * v for v in gain["ci"])
            cells.append("" if place == "plain" else f"${100 * gain['delta']:+.1f}$ $[{low:+.1f}, {high:+.1f}]$")
            body.append(" & ".join([label, *cells]) + r" \\")
    return [
        r"\begin{table}[t]",
        r"\caption{Why does the repeated manner help? One sentence is added to the prompt, and a classifier names the "
        r"four new manners (\%, chance 25\%, 24 development cases). Life repeats the everyday life on the card in the "
        r"same form, and Pointer only refers to the manner on the card. Vanilla GRPO averages three seeds. Gain is its "
        r"difference to no sentence, with 95\% intervals over cases.}\label{tab:places}",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}",
        r"\toprule",
        r"\textbf{Sentence} & Untrained & Vanilla & Gain \\",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table}",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("generate", "report"))
    p.add_argument("--fraction", type=float, default=0.17)
    args = p.parse_args()
    if CONFIG["run"] not in (FOUR, EIGHT):
        raise SystemExit("Set PATIENT_CONFIG to four.yaml or eight.yaml")
    if args.stage == "report":
        return report()
    generate(evaluate.Generator(args.fraction))


if __name__ == "__main__":
    main()
