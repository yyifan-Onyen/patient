"""Does the voice come back if the prompt repeats the manner of speaking right before the reply? No training.

``remind-SEED`` is Vanilla GRPO of that seed, and ``remindzero-SEED`` the untrained patient (an adapter of zeros, so
that both go through the same engine). ``remindsum-SEED`` is the sum of two updates (``analysis.soup``). The only
change is a last paragraph in the final clinician turn. The readers see the clinician line without it. One wording,
fixed before sampling (docs/experiment/2026-12-28_cross.md).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.remind make remind-20261207 remindzero-20261207
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.remind generate remind-20261207 --fraction 0.13
"""

import argparse
import shutil

import torch
from safetensors.torch import load_file, save_file

from ocd_bench.spec import template
from ocd_bench.store import write_json
from patientrsi import evaluate
from patientrsi.protocol import CKPT, CONFIG, EXP, ROOT, STEPS

from . import unseen
from .cross import EIGHT, FOUR, OLD
from .soup import RANK, lock

NOTE = "(Stay in your conversation style: {})"
KINDS = {"remind": "vanilla", "remindzero": "vanilla", "remindsum": "sum50_75"}  # name -> where its adapter comes from
TRAINED = ("near",)  # trained with the note (analysis.near), so there is no adapter to copy
STANDARD = evaluate.prompts
# Where the adapters come from. The test set is read in folders of their own, each with one lock.
NOTED = {FOUR: "cross-4b-note", EIGHT: "cross-8b-note"}
SOURCE = {FOUR: OLD, EIGHT: EIGHT, NOTED[FOUR]: OLD, NOTED[EIGHT]: EIGHT}


def remind(rows, manner):
    """The same prompts with the note after the last clinician line. ``manner`` gives the description for a row."""
    out = []
    for r in rows:
        *before, last = r["messages"]
        if last["role"] != "user":
            raise ValueError("The prompt must end with the clinician")
        text = f"{last['content']}\n\n{NOTE.format(manner(r))}"
        out.append(dict(r, messages=[*before, dict(last, content=text)]))
    return out


def described(cards, items):
    """Row -> the description on its own card."""
    styles, owner = template()["styles"], {it["item_id"]: it["patient_id"] for it in items}
    return lambda r: styles[cards[owner[r["item_id"]]]["style"]]


def prompts(cards, items, name, part):
    return remind(STANDARD(cards, items, "base", part), described(cards, items))


def make(name, zero=None, **record):
    kind, seed = name.rsplit("-", 1)
    zero, record = kind == "remindzero" if zero is None else zero, record or dict(note=NOTE)
    run = CKPT if kind == "remindsum" else CKPT.with_name(SOURCE[CONFIG["run"]])
    source = run / f"{KINDS.get(kind, 'vanilla')}-{seed}" / f"checkpoint-{STEPS}"
    dest = CKPT / name / f"checkpoint-{STEPS}"
    dest.mkdir(parents=True)
    weights = load_file(source / "adapter_model.safetensors")
    if zero:
        weights = {k: torch.zeros_like(v) for k, v in weights.items()}
    save_file(weights, dest / "adapter_model.safetensors", metadata={"format": "pt"})
    for f in ("adapter_config.json", "trainer_state.json"):
        shutil.copyfile(source / f, dest / f)
    write_json(ROOT / name / "done.json", dict(source=str(source), steps=STEPS, **record))


def new_manners(engine, name):
    """The design of ``analysis.unseen`` with the note, which describes the new manner as well."""
    cards, bank = evaluate.design("dev", "persona")
    rows = unseen.swap(STANDARD(cards, bank, "base", "persona"))
    rows = remind(rows, lambda r: unseen.NEW[r["manner"]])
    return [
        unseen.reply(r, r["manner"], t) for r, t in zip(rows, unseen.sample(lambda: engine, name, rows), strict=True)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("make", "lock", "generate"))
    p.add_argument("names", nargs="+")
    p.add_argument("--fraction", type=float, default=0.13)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--reason", help="why these policies are read on the test set, for the lock")
    args = p.parse_args()
    allowed = (*KINDS, *TRAINED) if args.stage == "generate" else KINDS
    if CONFIG["run"] not in SOURCE or any(n.rsplit("-", 1)[0] not in allowed for n in args.names):
        raise SystemExit(
            "Set PATIENT_CONFIG to four, eight, fournote or eightnote.yaml and name one of "
            + ", ".join(f"{k}-SEED" for k in KINDS)
        )
    if args.stage == "make":
        return [make(n) for n in args.names]
    if args.split == "test" and CONFIG["run"] not in NOTED.values():
        raise SystemExit("The test set is read with fournote.yaml and eightnote.yaml")
    if args.stage == "lock":
        if not args.reason or CONFIG["run"] not in NOTED.values():
            raise SystemExit("State a reason, and use fournote.yaml or eightnote.yaml")
        return print("Sealed", *lock(args.names, args.reason)["models"])
    if any(n.startswith("remindsum") for n in args.names):
        EXP["rank"] = RANK
    evaluate.prompts = prompts
    engine = evaluate.Generator(args.fraction)
    replies = {}
    for name in args.names:
        evaluate.generate(engine, args.split, name, "core")
        if args.split == "dev":
            replies[name] = new_manners(engine, name)
    if args.split == "test":
        return
    found = unseen.recognize_all([(r, list(unseen.NEW)) for r in replies.values()])
    for name, got in zip(replies, found, strict=True):
        print(name, "new manners", round(100 * sum(got.values()) / len(got), 1), flush=True)
        write_json(ROOT / "unseen" / f"remind-{name}-accuracy.json", got)


if __name__ == "__main__":
    main()
