"""Does turning the trained adapter down keep both the reaction and the voice?

LoRA adds W to the frozen weights. Here inference adds only a share of W, which lies on the straight line between the
untrained and the trained policy. Nothing is trained, so this is the cheapest thing to try against the lost voice. The
copies are policies of the 4B run folder, and the checkpoints they come from stay untouched. Shares and rule were fixed
before any reply was sampled (docs/experiment/2026-12-28_cross.md, 23:15).

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.soften soft50 soft75
"""

import argparse
import shutil

from ocd_bench.store import file_digest, read_json, write_json
from patientrsi.protocol import CKPT, CONFIG, ROOT, SEEDS, STEPS

from .cross import OLD
from .new_seeds import NEW

SHARE = {"soft50": 0.5, "soft75": 0.75}


def soften(source, dest, share):
    """Copy an adapter with its scale multiplied by ``share``."""
    config = read_json(source / "adapter_config.json")
    if config["alpha_pattern"] or config["rank_pattern"] or config.get("use_dora"):
        raise ValueError("The scale of this adapter is not one number")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "trainer_state.json"):
        if not (dest / name).exists():
            shutil.copyfile(source / name, dest / name)
        if file_digest(dest / name) != file_digest(source / name):
            raise ValueError(f"{dest / name} is not the file it was copied from")
    write_json(dest / "adapter_config.json", config | dict(lora_alpha=config["lora_alpha"] * share))
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kinds", nargs="+", choices=SHARE)
    p.add_argument("--seeds", nargs="+", type=int, choices=(*SEEDS, *NEW), default=SEEDS)
    args = p.parse_args()
    if CONFIG["run"] != "cross-4b":
        raise SystemExit("Set PATIENT_CONFIG=four.yaml")
    for kind in args.kinds:
        for seed in args.seeds:
            run = CKPT.with_name(OLD) if seed in SEEDS else CKPT
            source, name = run / f"vanilla-{seed}" / f"checkpoint-{STEPS}", f"{kind}-{seed}"
            soften(source, CKPT / name / f"checkpoint-{STEPS}", SHARE[kind])
            write_json(ROOT / name / "done.json", dict(source=str(source), share=SHARE[kind], steps=STEPS))
            print(name)


if __name__ == "__main__":
    main()
