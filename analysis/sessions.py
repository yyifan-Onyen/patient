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

from ocd_bench import downstream, readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import patient_messages
from ocd_bench.store import cached, read_json, write_json
from patientrsi import evaluate
from patientrsi.protocol import CKPT, CONFIG, EVAL, EXP, ROOT, STEPS
from patientrsi.traits import LETTERS, STYLES

from .acl_stats import paired
from .cross import OLD, RUNS
from .voices import question

SPLIT, TURNS, SEED = "dev", 6, 20261229
VERSIONS, TARGET = downstream.VERSIONS, downstream.TARGET
THERAPIST = dict(EVAL, max_tokens=160)
FOLDER = RUNS / "cross-4b" / "sessions"


def adapter(full):
    run, name = full.split("/")
    return None if name == "base" else CKPT.with_name(run) / name / f"checkpoint-{STEPS}"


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


def report():
    cards, _ = evaluate.design(SPLIT, "core")
    styles = {p: c["style"] for p, c in cards.items()}
    found = {f.parent.name: read_json(f) for f in sorted(FOLDER.glob("*/read.json"))}
    hit = lambda r: r["heard"] == r["style"]  # noqa: E731
    base = by_patient(found[f"{OLD}-base"]["manner"], hit)
    out = {}
    for name, x in found.items():
        own = by_patient(x["manner"], hit)
        d = paired([own], [base])
        turns = [100 * mean(hit(r) for r in x["manner"] if r["turn"] == t) for t in range(TURNS)]
        gaps = downstream.compare(x["outcomes"], 5000, 21)["gaps"]
        spread = {k: between(x["outcomes"], styles, k) for k in TARGET.values()}
        out[name] = dict(manner=100 * mean(own.values()), delta=d["delta"], ci=d["ci"], turns=turns, spread=spread)
        out[name]["gaps"] = {v: dict(gap=g["gap"], ci=g["ci95"]) for v, g in gaps.items()}
        print(
            f"{name:28s} manner {out[name]['manner']:.1f} minus untrained {100 * d['delta']:+.1f} "
            f"[{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}] by turn {[round(t, 1) for t in turns]}\n"
            f"{'':28s} original minus degraded "
            + "  ".join(
                f"{TARGET[v]} {g['gap']:+.2f} [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]" for v, g in gaps.items()
            )
            + f"\n{'':28s} between manners { ({k: round(v, 2) for k, v in spread.items()}) }"
        )
        for v, shares in x.get("good", {}).items():
            print(f"{'':28s} {v}: lines on the good pole", {k: round(100 * s) for k, s in shares.items()})
    seeds = [by_patient(x["manner"], hit) for n, x in found.items() if n.startswith(f"{OLD}-vanilla-")]
    if seeds:
        d = paired(seeds, [base] * len(seeds))
        print(
            f"Vanilla, {len(seeds)} seeds: {100 * d['delta']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"
        )
    write_json(FOLDER / "summary.json", out)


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
