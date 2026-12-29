"""Which layers of the trained update carry the reaction, and which the loss of the voice?

``analysis.inside`` finds the manner in the first layers of the trained policy as before training and hardly any of it
in the last ones. That describes states. Here we intervene. A copy of each Vanilla GRPO adapter drops the update of one
third of the layers, and the other two thirds stay as trained. Nothing is trained. The later layers were trained behind
the earlier ones, so a copy is a policy that no training has seen. Parts, seeds and expectations were fixed before any
reply was sampled (docs/experiment/2026-12-28_cross.md).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.depth skiplow skipmid skiphigh

The same command with eight.yaml makes the copies for 8B, whose model has as many layers. ``size`` instead of the parts
prints how the size of the trained update is divided among the thirds.
"""

import argparse
import re
import shutil

import torch
from safetensors.torch import load_file, save_file

from ocd_bench.store import write_json
from patientrsi.protocol import CKPT, CONFIG, ROOT, SEEDS, STEPS

from .cross import EIGHT, FOUR, OLD

LAYERS = 36
SOURCE = {FOUR: OLD, EIGHT: EIGHT}  # where the Vanilla GRPO adapters of a size are
THIRDS = {"skiplow": range(0, 12), "skipmid": range(12, 24), "skiphigh": range(24, 36)}
# Only the middle third mattered, so it is cut once more. Fixed on 2026-12-29 at 04:09, after the thirds were read.
FINER = {"skip13": range(12, 16), "skip17": range(16, 20), "skip21": range(20, 24)}
SKIPPED = THIRDS | FINER


def drop(adapter, layers):
    """The adapter without the update of these layers. The shapes stay, so every engine setting still fits."""
    out, seen = {}, set()
    for key, x in adapter.items():
        layer = int(re.search(r"\.layers\.(\d+)\.", key).group(1))
        seen.add(layer)
        out[key] = torch.zeros_like(x) if layer in layers and ".lora_B." in key else x
    if seen != set(range(len(seen))) or not set(layers) <= seen:
        raise ValueError(f"The adapter covers other layers: {sorted(seen)}")
    return out


def shares(adapter):
    """Share of every third in the squared norm of the update, the product of both LoRA matrices."""
    out = dict.fromkeys(THIRDS, 0.0)
    for key, a in adapter.items():
        if ".lora_A." in key:
            b, layer = adapter[key.replace("lora_A", "lora_B")], int(re.search(r"\.layers\.(\d+)\.", key).group(1))
            part = next(k for k, v in THIRDS.items() if layer in v)
            out[part] += float(((b.T.float() @ b.float()) * (a.float() @ a.T.float())).sum())
    return {k: v / sum(out.values()) for k, v in out.items()}


def trained(seed):
    return CKPT.with_name(SOURCE[CONFIG["run"]]) / f"vanilla-{seed}" / f"checkpoint-{STEPS}"


def make(kind, seed):
    source = trained(seed)
    name = f"{kind}-{seed}"
    dest = CKPT / name / f"checkpoint-{STEPS}"
    dest.mkdir(parents=True, exist_ok=True)
    adapter = load_file(source / "adapter_model.safetensors")
    save_file(drop(adapter, SKIPPED[kind]), dest / "adapter_model.safetensors", metadata={"format": "pt"})
    for file in ("adapter_config.json", "trainer_state.json"):
        shutil.copyfile(source / file, dest / file)
    skipped = [SKIPPED[kind].start + 1, SKIPPED[kind].stop]
    write_json(ROOT / name / "done.json", dict(source=str(source), skipped_layers=skipped, steps=STEPS))
    print(name, "without the update of layers", *skipped)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kinds", nargs="+", choices=("size", *SKIPPED))
    args = p.parse_args()
    if CONFIG["run"] not in SOURCE:
        raise SystemExit("Set PATIENT_CONFIG=four.yaml or eight.yaml")
    if args.kinds == ["size"]:
        for seed in SEEDS:
            got = shares(load_file(trained(seed) / "adapter_model.safetensors"))
            print(seed, {k: round(100 * v, 1) for k, v in got.items()})
        return
    for kind in args.kinds:
        for seed in SEEDS:
            if (ROOT / f"{kind}-{seed}" / "done.json").exists():
                raise SystemExit(f"{kind}-{seed} exists, and its replies may be stored already")
            make(kind, seed)


if __name__ == "__main__":
    main()
