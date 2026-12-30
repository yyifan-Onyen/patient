"""Weighted sums of two LoRA updates of the same base, without training."""

import shutil

import torch
from safetensors.torch import load_file, save_file

from ocd_bench.store import read_json, write_json

from .protocol import CHECKPOINTS, RUN, RUNS, SEEDS, STEPS, TRAINING

WEIGHTS = {"merged": (0.5, 0.75), "half": (0.5, 0.5)}


def parts(kind, seed):
    """Reaction GRPO adds the two updates of one seed. The control with the same budget adds two reaction updates."""
    if kind == "merged":
        return f"reaction-{seed}", f"identity-{seed}"
    return f"reaction-{seed}", f"reaction-{SEEDS[(SEEDS.index(seed) + 1) % len(SEEDS)]}"


def add(one, two, weights):
    """Stack the factors, so that the new B @ A is the weighted sum of the two."""
    if one.keys() != two.keys():
        raise ValueError("The updates cover different layers")
    out = {}
    for key in one:
        if ".lora_A." in key:
            out[key] = torch.cat([one[key], two[key]], 0)
        elif ".lora_B." in key:
            out[key] = torch.cat([w * x[key] for w, x in zip(weights, (one, two), strict=True)], 1)
        else:
            raise ValueError(f"Not a LoRA factor: {key}")
    return {k: v.contiguous() for k, v in out.items()}


def merge(name):
    kind, seed = name.rsplit("-", 1)
    names = parts(kind, int(seed))
    sources = [CHECKPOINTS / RUN / n / f"checkpoint-{STEPS}" for n in names]
    if not all((RUNS / RUN / n / "done.json").exists() for n in names):
        raise FileNotFoundError(f"{names} must be trained first")
    dest = CHECKPOINTS / RUN / name / f"checkpoint-{STEPS}"
    dest.mkdir(parents=True)
    tensors = add(*(load_file(s / "adapter_model.safetensors") for s in sources), WEIGHTS[kind])
    save_file(tensors, dest / "adapter_model.safetensors", metadata={"format": "pt"})
    # Twice the rank with twice alpha keeps the scale of the parts.
    size = dict(r=2 * TRAINING["rank"], lora_alpha=2 * TRAINING["alpha"])
    write_json(dest / "adapter_config.json", read_json(sources[0] / "adapter_config.json") | size)
    shutil.copyfile(sources[0] / "trainer_state.json", dest / "trainer_state.json")
    write_json(RUNS / RUN / name / "done.json", dict(parts=names, weights=WEIGHTS[kind]))
    print("Merged", name, names, WEIGHTS[kind])
