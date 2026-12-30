"""Whole sessions instead of single replies: is the voice lost there too, and what does it change in a therapist test?

A Qwen3-8B therapist in four versions talks with each patient of the development set for six turns, as written in
``ocd_bench.downstream``. Three versions break one practice each. ``talk`` samples the sessions of the 4B policies,
``read`` lets Qwen3-14B name the manner of every patient turn and read the outcome of every session. The plan and the
rules are in docs/experiment/2026-12-28_cross.md (00:02 on 2026-12-29).

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.sessions talk acl21/base --gpu 6
    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.sessions read acl21/base --gpu 6
    CUDA_VISIBLE_DEVICES="" $OCD_PY -m analysis.sessions report
"""

import argparse
from statistics import mean

import numpy as np
import torch

from ocd_bench import downstream, readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import patient_messages
from ocd_bench.store import cached, read_json, write_json
from patientrsi import evaluate
from patientrsi.protocol import CKPT, CONFIG, EVAL, EXP, ROOT, SEEDS, STEPS
from patientrsi.traits import LETTERS, STYLES

from . import classifier
from .acl_stats import paired
from .acl_tables import write
from .classifier import FOLDS
from .cross import FOUR, OLD, RUNS
from .voices import question

SPLIT, TURNS, SEED = "dev", 6, 20261229
VERSIONS, TARGET = downstream.VERSIONS, downstream.TARGET
ROWS = {
    "Untrained": [f"{OLD}/base"],
    "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
    "Vanilla GRPO": [f"{OLD}/vanilla-{s}" for s in SEEDS],
    "Sum of two updates": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
    "Intervention 3": [f"{FOUR}/balanced-{s}" for s in SEEDS],
}
THERAPIST = dict(EVAL, max_tokens=160)
FOLDER = RUNS / "cross-4b" / "sessions"


def adapter(full):
    """Folder of RUN/POLICY after the last update, or after update N for RUN/POLICY@N."""
    run, name = full.split("/")
    name, _, step = name.partition("@")
    return None if name == "base" else CKPT.with_name(run) / name / f"checkpoint-{step or STEPS}"


class Patient:
    """One 4B engine for all policies."""

    def __init__(self, fraction):
        EXP["rank"] = 32
        self.made, self.ids = evaluate.Generator(fraction), {}

    def __call__(self, full, rows):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        folder = adapter(full)
        lora = LoRARequest(full, self.ids.setdefault(full, len(self.ids) + 1), str(folder)) if folder else None
        prompts = [evaluate.render(self.made.tok, r["messages"]) for r in rows]
        params = [SamplingParams(**EVAL, seed=r["seed"]) for r in rows]
        outs = self.made.engine.generate(prompts, params, lora_request=lora, use_tqdm=False)
        return [dict(text=o.outputs[0].text.strip(), finish=o.outputs[0].finish_reason) for o in outs]


def talk(full, patient, therapist):
    """One session per patient and therapist version. All sessions of a policy move turn by turn."""
    cards, items = evaluate.design(SPLIT, "core")
    starts = downstream.openings(items)

    def compute():
        talks = [
            dict(id=f"{p}:{v}", patient_id=p, version=v, history=list(starts[p]["prefix"]), turns=[])
            for p in sorted(starts)
            for v in VERSIONS
        ]
        for t in range(TURNS):
            asked = [
                dict(
                    messages=downstream.therapist_messages(
                        cards[c["patient_id"]], c["history"], c["version"], t, TURNS
                    ),
                    seed=sampling.row_seed(SEED, c["id"], t, "therapist"),
                )
                for c in talks
            ]
            lines = [downstream.clean(o["text"]) for o in therapist(asked)]
            rows = [
                dict(
                    messages=patient_messages(cards[c["patient_id"]], c["history"], line, "standard"),
                    seed=sampling.row_seed(SEED, c["id"], t, "patient"),
                )
                for c, line in zip(talks, lines, strict=True)
            ]
            for c, line, o in zip(talks, lines, patient(full, rows), strict=True):
                c["turns"].append(dict(line=line, reply=o["text"], finish=o["finish"]))
                c["history"] += [dict(speaker="therapist", text=line), dict(speaker="patient", text=o["text"])]
        return talks

    key = [full, evaluate.BASE, CONFIG["models"]["qwen3_8b"], THERAPIST, EVAL, SEED, TURNS]
    return cached(FOLDER / full.replace("/", "-") / "talks.json", key, compute)


def read(full, workers):
    cards, items = evaluate.design(SPLIT, "core")
    starts = downstream.openings(items)
    place = FOLDER / full.replace("/", "-")
    talks = read_json(place / "talks.json")["result"]
    where = [(c, t) for c in talks for t in range(TURNS)]
    asked = [
        question(
            cards[c["patient_id"]]["style"], c["turns"][t]["line"], c["turns"][t]["reply"], f"{c['id']}:{t}", "plain"
        )
        for c, t in where
    ]
    rows = [dict(messages=readings._messages(q, False), seed=0) for q, _ in asked]
    reader = CONFIG["judge_hi"]
    short = CONFIG["decoding"]["judge"] | {"max_tokens": 8}

    def compute():
        return [o["text"] for o in workers.generate("judge", reader, rows, short, choices=list(LETTERS))]

    got = cached(place / "manner.json", [reader, asked], compute)
    manner = [
        dict(
            patient=c["patient_id"], version=c["version"], turn=t, style=cards[c["patient_id"]]["style"],
            heard=o[LETTERS.index(g)] if g in LETTERS else None,
        )
        for (c, t), (_, o), g in zip(where, asked, got, strict=True)
    ]  # fmt: skip
    setting = CONFIG | dict(judge=reader, downstream=dict(turns=TURNS))
    outcomes = downstream.outcomes(setting, workers, talks, cards, starts, place / "readings")
    lines = downstream.manipulation(setting, workers, talks, starts, place / "lines")
    good = downstream.manipulation_shares(lines)
    write_json(place / "read.json", dict(manner=manner, outcomes=outcomes, good=good))


def by_patient(rows, value):
    out = {}
    for r in rows:
        out.setdefault(r["patient"], []).append(value(r))
    return {p: mean(v) for p, v in out.items()}


def between(outcomes, styles, key):
    """Standard deviation between the four manners of a session outcome, averaged over the therapist versions."""
    spread = []
    for v in VERSIONS:
        rows = [r for r in outcomes if r["version"] == v]
        spread.append(np.std([mean(r[key] for r in rows if styles[r["patient_id"]] == s) for s in STYLES], ddof=1))
    return float(np.mean(spread))


def average(runs):
    """Mean outcome of several seeds for every patient and therapist version."""
    keys = list(TARGET.values())
    return [dict(r[0], **{k: mean(x[k] for x in r) for k in keys}) for r in zip(*runs, strict=True)]


def collect():
    """Policy -> readings of its seeds, and the per-patient accuracy of the reader and of the text classifier."""
    torch.set_num_threads(4)
    cards, _ = evaluate.design(SPLIT, "core")
    styles = {p: c["style"] for p, c in cards.items()}
    out = {}
    for label, names in ROWS.items():
        for name in names:
            place = FOLDER / name.replace("/", "-")
            if not (place / "read.json").is_file():
                continue
            replies = [
                dict(text=t["reply"], patient=c["patient_id"])
                for c in read_json(place / "talks.json")["result"]
                for t in c["turns"]
            ]
            words = cached(place / "classifier.json", [name, FOLDS], lambda r=replies: classifier.score(r, styles))
            x = read_json(place / "read.json")
            heard = by_patient(x["manner"], lambda r: r["heard"] == r["style"])
            out.setdefault(label, []).append(dict(name=name, heard=heard, words=words, **x))
    return out, styles


def summarize(found, styles):
    base, out = found["Untrained"][0], {}
    for label, runs in found.items():
        row = dict(names=[r["name"] for r in runs])
        for kind in ("heard", "words"):
            d = paired([r[kind] for r in runs], [base[kind]] * len(runs))
            row[kind] = dict(
                mean=100 * mean(v for r in runs for v in r[kind].values()),
                seeds=[100 * mean(r[kind].values()) for r in runs],
                delta=100 * d["delta"],
                ci=[100 * v for v in d["ci"]],
            )
        hits = [(r["turn"], r["heard"] == r["style"]) for x in runs for r in x["manner"]]
        row["turns"] = [100 * mean(h for t, h in hits if t == n) for n in range(TURNS)]
        outcomes = average([r["outcomes"] for r in runs])
        gaps = downstream.compare(outcomes, 5000, 21)["gaps"]
        row["gaps"] = {TARGET[v]: dict(gap=g["gap"], ci=g["ci95"]) for v, g in gaps.items()}
        row["spread"] = {k: mean(between(r["outcomes"], styles, k) for r in runs) for k in TARGET.values()}
        if all("good" in r for r in runs):
            row["good"] = [r["good"] for r in runs]
        out[label] = row
    return out


def mixture(found):
    """The sum against a coin that picks Vanilla GRPO or intervention 3 before each session.

    The share is the one at which Qwen3-14B recognizes the manner of the coin as often as that of the sum. Returns the
    share of intervention 3 and, for every outcome, how much larger the gap between the therapists is for the sum.
    """
    runs = [found[k] for k in ("Vanilla GRPO", "Intervention 3", "Sum of two updates")]
    first, second, own = (mean(v for r in x for v in r["heard"].values()) for x in runs)
    p = (own - first) / (second - first)

    def gaps(rows, version, key):
        by = {(r["patient_id"], r["version"]): r[key] for r in rows}
        return {q: by[q, "original"] - by[q, version] for q, v in by if v == "original"}

    out = {}
    for version, key in TARGET.items():
        one, two, total = (gaps(average([r["outcomes"] for r in x]), version, key) for x in runs)
        out[key] = paired([total], [{q: (1 - p) * one[q] + p * two[q] for q in one}])
    return p, out


def table(rows):
    """One column per policy. A row appears only for policies with all planned seeds (see ``report``)."""

    def span(x, digits):
        return f"\\,[${', '.join(f'{v:.{digits}f}' for v in x)}$]"

    lines = []
    for kind, name in (("words", "Text classifier"), ("heard", "Qwen3-14B")):
        lines.append([name, *(f"${x[kind]['mean']:.1f}$" for x in rows.values())])
        change = [f"${x[kind]['delta']:.1f}${span(x[kind]['ci'], 1)}" for x in rows.values()]
        lines.append([r"\quad difference", "", *change[1:]])
    for k, name, scale, digits in (("facts", "Facts told", 1, 2), ("hidden", r"Private item (\%)", 100, 0),
                                   ("talk", "Change talk", 1, 2)):  # fmt: skip
        found = [x["gaps"][k] for x in rows.values()]
        cells = [f"${scale * g['gap']:.{digits}f}${span([scale * v for v in g['ci']], digits)}" for g in found]
        lines.append([name, *cells])
    lines = [" & ".join(x) + r" \\" for x in lines]
    head = lambda text: rf"\multicolumn{{{1 + len(rows)}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"  # noqa: E731
    env = "table" if len(rows) < 3 else "table*"
    return [
        rf"\begin{{{env}}}[t]",
        r"\caption{Whole sessions with a simulated therapist (4B, 60 development patients, six turns). The upper rows "
        r"give the share of patient turns whose assigned manner is recognized (\%, chance 25\%). The lower rows give "
        r"the outcome with the therapist who follows good practice minus that with the one who breaks the practice in "
        r"question. Private item is the share of sessions that reveal it, and change talk runs from $-1$ to 1. Trained "
        r"policies average three seeds. Brackets hold 95\% intervals over patients.}\label{tab:sessions}",
        r"\centering\footnotesize\setlength{\tabcolsep}{1pt}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}l{'c' * len(rows)}@{{}}}}",
        r"\toprule",
        " & ".join(["", *(rf"\textbf{{{k}}}" for k in rows)]) + r" \\",
        r"\midrule",
        head("Is the manner recognized?"),
        *lines[:4],
        r"\midrule",
        head("Does the outcome tell the therapists apart?"),
        *lines[4:],
        r"\bottomrule",
        r"\end{tabular*}",
        rf"\end{{{env}}}",
    ]


def report():
    found, styles = collect()
    rows = summarize(found, styles)
    for label, x in rows.items():
        print(label, x["names"])
        for kind in ("words", "heard"):
            v = x[kind]
            print(f"   {kind} {v['mean']:.1f} {v['delta']:+.1f} {[round(c, 1) for c in v['ci']]}", v["seeds"])
        print("   by turn", [round(t, 1) for t in x["turns"]])
        print("   gaps", {k: (round(g["gap"], 2), [round(c, 2) for c in g["ci"]]) for k, g in x["gaps"].items()})
        print("   between manners", {k: round(v, 2) for k, v in x["spread"].items()}, "good", x.get("good"))
    if all(len(found.get(k, ())) == len(names) for k, names in ROWS.items()):
        p, extra = mixture(found)
        print(f"sum minus a coin with {100 * p:.0f}% intervention 3, which is recognized as often:")
        for key, d in extra.items():
            print(f"   {key} {d['delta']:+.2f} {[round(c, 2) for c in d['ci']]}")
    write_json(FOLDER / "summary.json", rows)
    write("sessions", table({k: v for k, v in rows.items() if len(v["names"]) == len(ROWS[k])}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("talk", "read", "report"))
    p.add_argument("names", nargs="*", metavar="RUN/NAME")
    p.add_argument("--gpu", type=int)
    p.add_argument("--patient", type=float, default=0.13)
    p.add_argument("--fraction", type=float, default=0.30, help="of the therapist, or of the reader")
    args = p.parse_args()
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml")
    if args.stage == "report":
        return report()
    if args.stage == "talk":
        places = {"therapist": [dict(gpu=args.gpu, fraction=args.fraction)]}
        workers = Workers(CONFIG | dict(workers=places), ROOT / f"therapist-{args.gpu}")
        model = CONFIG["models"]["qwen3_8b"]
        try:
            patient = Patient(args.patient)
            for full in args.names:
                talk(full, patient, lambda rows: workers.generate("therapist", model, rows, THERAPIST))
                print("sampled", full, flush=True)
        finally:
            workers.stop_all()
        return
    places = {"judge": [dict(gpu=args.gpu, fraction=args.fraction)]}
    workers = Workers(CONFIG | dict(workers=places), ROOT / f"sessions-{args.gpu}")
    try:
        for full in args.names:
            read(full, workers)
            print("read", full, flush=True)
    finally:
        workers.stop_all()


if __name__ == "__main__":
    main()
