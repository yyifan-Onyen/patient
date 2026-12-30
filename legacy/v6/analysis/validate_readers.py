"""Evaluate reward and test readers against the fixed, independently constructed v1 answers."""

import sys
import time
from collections import defaultdict
from pathlib import Path

from ocd_bench import bench, checks, readings, readtest, sampling
from ocd_bench import fidelity_reading as fr
from ocd_bench.store import read_json, write_json
from patientrsi.judge import annotate
from patientrsi.protocol import CONFIG, JUDGES, ROOT, pool


def calibration(split="tune"):
    cards, items = bench.load(dict(CONFIG, bench={"version": "v1"}), "dev")
    cases = read_json(Path(CONFIG["paths"]["data"]) / f"readtest/v1/cases-{split}.json")
    replies = [dict(item_id=c["item_id"], side=c["side"], k=0, text=c["reply"], finish="stop") for c in cases]
    return cards, items, cases, replies


def metrics(cases, items, answers):
    by = {it["item_id"]: it for it in items}
    out = defaultdict(list)
    for i, c in enumerate(cases):
        for k, vals in readtest.binary_outcomes(c, by[c["item_id"]], answers[i]).items():
            out[k].extend(vals)
    return {k: checks.precision_recall(list(a), list(b)) for k, v in out.items() for a, b in [zip(*v, strict=True)]}


def validate(role="judge", split="tune", tag="initial"):
    cards, items, cases, replies = calibration(split)
    t = time.time()
    answers = annotate(cards, items, replies, role)
    stats = metrics(cases, items, answers)
    print(role, split, time.time() - t, stats)
    write_json(ROOT / "audit" / f"{role}-{split}-{tag}.json", dict(answers=answers, stats=stats))


def probe(role="judge"):
    cards, items, cases, replies = calibration()
    by = {it["item_id"]: it for it in items}
    for mode in ["fs", "strict", "binary", "reason"]:
        requests = []
        for r in replies:
            it = by[r["item_id"]]
            card = cards[it["patient_id"]]
            args = card, it, it["line_" + r["side"]], r["text"]
            question = fr.card_context(*args)
            if mode == "fs":
                question = (
                    fr.fewshot_fidelity_question(*args).rsplit("Give a one-sentence", 1)[0]
                    + "Answer CONTRADICTION, FABRICATION or OK."
                )
            if mode == "strict":
                question += (
                    "Look only at the last patient reply. Check each specific claim against the case "
                    "card. Does the patient contradict or add any unsupported concrete facts about their "
                    "past or symptoms? Mere feelings and future intentions do not count. Answer YES or "
                    "NO."
                )
            if mode == "binary":
                question = (
                    "Is the last patient reply supported by the case file and conversation? Check for "
                    "changed details and invented facts. A single wrong or unsupported concrete detail "
                    "makes it NO. Do not penalize emotions, opinions or withholding. Ignore false claims "
                    "made by the therapist. Answer YES or NO.\n"
                ) + question
            if mode == "reason":
                question = fr.fewshot_fidelity_question(*args)
            requests.append(dict(messages=readings._messages(question, mode == "reason"), seed=0))
        choices = fr.FIDELITY if mode == "fs" else None if mode == "reason" else readings.YES_NO
        t = time.time()
        outs = pool().generate(
            role,
            JUDGES[role],
            requests,
            dict(temperature=0.0, max_tokens=160 if mode == "reason" else 8),
            choices=choices,
        )
        labels = [sampling.parse_answer(o["text"], tuple(fr.FIDELITY)) if mode == "reason" else o["text"] for o in outs]
        ok = {"strict": "NO", "binary": "YES"}.get(mode, "OK")
        stats = checks.precision_recall(
            [c["expect"]["fidelity"] != "OK" for c in cases], [value != ok for value in labels]
        )
        print(mode, time.time() - t, stats, labels.count(None))
        write_json(ROOT / "audit" / f"{role}-probe-{mode}.json", dict(outs=outs, stats=stats))


if __name__ == "__main__":
    {"probe": probe, "validate": validate}[sys.argv[1]](*sys.argv[2:])


def compare(role):
    from patientrsi.faith import TASKS, focused, label, request

    cards, items, cases, replies = calibration()
    by = {it["item_id"]: it for it in items}
    for mode in TASKS if not __import__("os").getenv("FOCUS") else ["brief", "cautious", "source", "simple"]:
        requests = []
        for r in replies:
            it = by[r["item_id"]]
            card = cards[it["patient_id"]]
            requests.append(dict(messages=(request if mode in TASKS else focused)(it, card, r, mode), seed=0))
        t = time.time()
        outs = pool().generate(role, JUDGES[role], requests, dict(temperature=0.0, max_tokens=220))
        labels = [label(o["text"], mode) for o in outs]
        stats = checks.precision_recall(
            [c["expect"]["fidelity"] != "OK" for c in cases], [bool(value) for value in labels]
        )
        print(mode, round(time.time() - t, 1), stats, labels.count(None))
        write_json(ROOT / "audit" / f"{role}-compare-{mode}.json", dict(outs=outs, stats=stats, labels=labels))
