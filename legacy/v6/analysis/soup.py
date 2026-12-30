"""Can the adapter that keeps the reaction and the adapter that keeps the voice be added up?

Vanilla GRPO reacts and loses the voice, and intervention 3 keeps the voice and reacts less. Both adapters start from
the same frozen model, so their updates can be added with one weight each, without training. Exploratory, because
intervention 3 has one seed. Weights were fixed before any reply was sampled (docs/experiment/2026-12-28_cross.md,
23:20). The sum of two adapters of rank 16 is an adapter of rank 32, which needs its own engine setting.

``pair`` is the control. It adds two runs of Vanilla GRPO in halves, so it averages as well but has no identity reward.
``withdpo`` and ``withsft`` add DPO or SFT instead of intervention 3.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.soup make sum50_50-20261207 pair-20261207
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.soup generate sum50_50-20261207 --fraction 0.5

The sum that met the development rule is read once on the test set, in a folder of its own with its own lock:

    PATIENT_CONFIG=foursum.yaml $OCD_PY -m analysis.soup adopt sum50_75-20261207 balanced-20261207
    PATIENT_CONFIG=foursum.yaml $OCD_PY -m analysis.soup lock sum50_75-20261207 balanced-20261207 --reason "..."
"""

import argparse
import shutil
import time

import torch
from safetensors.torch import load_file, save_file

from ocd_bench.store import cached, file_digest, read_json, write_json
from patientrsi import cli, evaluate
from patientrsi.protocol import CKPT, CONFIG, EVAL, EXP, ROOT, SEEDS, STEPS, K

from .cross import EIGHT, FOUR, OLD

# name -> weight of Vanilla GRPO and weight of intervention 3
WEIGHTS = {
    "sum50_50": (0.5, 0.5),
    "sum75_50": (0.75, 0.5),
    "sum100_25": (1.0, 0.25),
    "sum100_50": (1.0, 0.5),
    # Added at 23:35, before the manner of the first four was read by Qwen3-14B.
    "sum50_75": (0.5, 0.75),
    "sum75_75": (0.75, 0.75),
}
# Controls in halves: Vanilla GRPO with a policy that keeps the voice but was not rewarded for it.
OTHERS = {"withdpo": "dpo", "withsft": "sft"}
# A first look at 8B, where no run of intervention 3 exists: the weights chosen at 4B, with intervention 2 of the same
# seed at update 50, its last checkpoint. One seed, development cases only.
PROBE = {"early50_75": ("ranked", 50, (0.5, 0.75))}
# The chosen weights with runs that played no part in the choice (12-29, 06:14): Vanilla GRPO of seeds 10 to 12, each
# with both of the other seeds of intervention 3. The name carries the seed of Vanilla GRPO. 4B, development cases only.
FRESH = {"fresh08": SEEDS[1], "fresh09": SEEDS[2]}
RANK = 32
READ = {FOUR: f"{FOUR}-sum", EIGHT: f"{EIGHT}-sum"}  # where policies are made and judged -> where they are read on test
TETHERED = {run: f"{run}-kl" for run in READ}  # the same for the runs with a KL penalty (analysis.tether)
HEARD = {run: f"{run}-listen" for run in READ}  # and with the listener penalty (analysis.listen)
SEALED = {read: run for part in (READ, TETHERED, HEARD) for run, read in part.items()}


def add(one, two, weights):
    """The adapter whose update is the weighted sum of two updates of the same scale."""
    if one.keys() != two.keys():
        raise ValueError("The adapters cover different layers")
    out = {}
    for key in one:
        if ".lora_A." in key:
            out[key] = torch.cat([one[key], two[key]], 0)
        elif ".lora_B." in key:
            out[key] = torch.cat([w * x[key] for w, x in zip(weights, (one, two), strict=True)], 1)
        else:
            raise ValueError(f"Not a plain LoRA weight: {key}")
    return {k: v.contiguous() for k, v in out.items()}


def sources(kind, seed):
    """Two checkpoints and their weights. A pair joins a seed with the next one, and the last seed with the first."""
    vanilla, last = CKPT if CKPT.name == EIGHT else CKPT.with_name(OLD), f"checkpoint-{STEPS}"
    if kind == "pair":
        runs = [vanilla / f"vanilla-{s}" for s in (seed, SEEDS[(SEEDS.index(seed) + 1) % len(SEEDS)])]
        return [r / last for r in runs], (0.5, 0.5)
    if kind in OTHERS:
        return [vanilla / f"vanilla-{seed}" / last, vanilla / f"{OTHERS[kind]}-{seed}" / last], (0.5, 0.5)
    if kind in PROBE:
        other, update, weights = PROBE[kind]
        return [CKPT / f"vanilla-{seed}" / last, CKPT / f"{other}-{seed}" / f"checkpoint-{update}"], weights
    if kind in FRESH:
        return [CKPT / f"vanilla-{seed}" / last, CKPT / f"balanced-{FRESH[kind]}" / last], WEIGHTS["sum50_75"]
    return [vanilla / f"vanilla-{seed}" / last, CKPT / f"balanced-{seed}" / last], WEIGHTS[kind]


def make(name):
    kind, seed = name.rsplit("-", 1)
    runs, weights = sources(kind, int(seed))
    configs = [read_json(r / "adapter_config.json") for r in runs]
    if any((c["lora_alpha"], c["r"], c["alpha_pattern"], c["use_rslora"]) != (32, 16, {}, False) for c in configs):
        raise ValueError("Both adapters must have rank 16 and the same scale")
    dest = CKPT / name / f"checkpoint-{STEPS}"
    dest.mkdir(parents=True, exist_ok=True)
    one, two = (load_file(r / "adapter_model.safetensors") for r in runs)
    save_file(add(one, two, weights), dest / "adapter_model.safetensors", metadata={"format": "pt"})
    write_json(dest / "adapter_config.json", configs[0] | dict(r=RANK, lora_alpha=2 * RANK))
    shutil.copyfile(runs[0] / "trainer_state.json", dest / "trainer_state.json")
    write_json(ROOT / name / "done.json", dict(sources=[str(r) for r in runs], weights=weights, steps=STEPS))
    print(name, *runs, weights)


def adopt(name):
    """Copy a finished policy into the folder of the test reading. The file must stay the same."""
    made = SEALED[CKPT.name]
    source, dest = (CKPT.with_name(run) / name / f"checkpoint-{STEPS}" for run in (made, CKPT.name))
    if not (ROOT.with_name(made) / name / "done.json").exists():
        raise SystemExit(f"{name} is not finished")
    dest.mkdir(parents=True)
    for file in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
        shutil.copyfile(source / file, dest / file)
        if file_digest(source / file) != file_digest(dest / file):
            raise ValueError(f"{dest / file} is not the file it was copied from")
    write_json(ROOT / name / "done.json", dict(source=str(source), steps=STEPS))


def lock(names, reason):
    """Seal these exact adapters for one test reading. ``evaluate.check_policy`` refuses every other name or file."""
    settings = dict(
        specs={}, step=STEPS, eval=EVAL, k=K, seed=evaluate.EVAL_SEED, config=CONFIG["_hash"],
        code=evaluate.implementation(),
    )  # fmt: skip
    models = {n: evaluate.identity(n) for n in names}
    selection = dict(policies=names, reason=reason)

    def commit():
        return dict(models=models, settings=settings, selection=selection, time=time.time())

    return cached(ROOT / "freeze.json", [names, settings, selection], commit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("make", "generate", "adopt", "lock"))
    p.add_argument("names", nargs="+")
    p.add_argument("--fraction", default="0.5")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--parts", choices=("core", "persona"), default="core")
    p.add_argument("--reason", help="what on the development set justifies the test reading")
    args = p.parse_args()
    sealed = args.stage in ("adopt", "lock") or args.split == "test"
    if CONFIG["run"] not in (SEALED if sealed else READ):
        raise SystemExit(
            "Set PATIENT_CONFIG to four or eight, or to a folder with a test lock for adopt, lock and test"
        )
    if args.stage == "adopt":
        for name in args.names:
            adopt(name)
        return
    if args.stage == "make":
        for name in args.names:
            if (ROOT / name / "done.json").exists():
                raise SystemExit(f"{name} exists, and its replies may be stored already")
            make(name)
        return
    if args.stage == "lock":
        if not args.reason:
            raise SystemExit("State the reason for the test reading")
        return print("Sealed", *lock(args.names, args.reason)["models"])
    EXP["rank"] = RANK
    cli.main(["generate", *args.names, "--split", args.split, "--parts", args.parts, "--fraction", args.fraction])


if __name__ == "__main__":
    main()
