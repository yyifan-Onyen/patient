"""Can the adapter that keeps the reaction and the adapter that keeps the voice be added up?

Vanilla GRPO reacts and loses the voice, and intervention 3 keeps the voice and reacts less. Both adapters start from
the same frozen model, so their updates can be added with one weight each, without training. Exploratory, because
intervention 3 has one seed. Weights were fixed before any reply was sampled (docs/experiment/2026-12-28_cross.md,
23:20). The sum of two adapters of rank 16 is an adapter of rank 32, which needs its own engine setting.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.soup make
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.soup generate --fraction 0.5
"""

import argparse
import shutil

import torch
from safetensors.torch import load_file, save_file

from ocd_bench.store import read_json, write_json
from patientrsi import cli
from patientrsi.protocol import CKPT, CONFIG, EXP, ROOT, SEEDS, STEPS

from .cross import OLD

# name -> weight of Vanilla GRPO and weight of intervention 3
WEIGHTS = {"sum50_50": (0.5, 0.5), "sum75_50": (0.75, 0.5), "sum100_25": (1.0, 0.25), "sum100_50": (1.0, 0.5)}
RANK = 32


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


def make(seed=SEEDS[0]):
    sources = [CKPT.with_name(OLD) / f"vanilla-{seed}", CKPT / f"balanced-{seed}"]
    sources = [s / f"checkpoint-{STEPS}" for s in sources]
    configs = [read_json(s / "adapter_config.json") for s in sources]
    if any((c["lora_alpha"], c["r"], c["alpha_pattern"], c["use_rslora"]) != (32, 16, {}, False) for c in configs):
        raise ValueError("Both adapters must have rank 16 and the same scale")
    one, two = (load_file(s / "adapter_model.safetensors") for s in sources)
    for name, weights in WEIGHTS.items():
        dest = CKPT / f"{name}-{seed}" / f"checkpoint-{STEPS}"
        dest.mkdir(parents=True, exist_ok=True)
        save_file(add(one, two, weights), dest / "adapter_model.safetensors", metadata={"format": "pt"})
        write_json(dest / "adapter_config.json", configs[0] | dict(r=RANK, lora_alpha=2 * RANK))
        shutil.copyfile(sources[0] / "trainer_state.json", dest / "trainer_state.json")
        done = dict(sources=[str(s) for s in sources], weights=weights, steps=STEPS)
        write_json(ROOT / f"{name}-{seed}" / "done.json", done)
        print(f"{name}-{seed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("make", "generate"))
    p.add_argument("--fraction", default="0.5")
    args = p.parse_args()
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml")
    if args.stage == "make":
        return make()
    EXP["rank"] = RANK
    names = [f"{n}-{SEEDS[0]}" for n in WEIGHTS]
    cli.main(["generate", *names, "--split", "dev", "--parts", "core", "--fraction", args.fraction])


if __name__ == "__main__":
    main()
