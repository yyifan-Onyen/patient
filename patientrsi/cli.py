"""Training and evaluation of the main study. Run through scripts/patient.sh, which fixes the GPU and the paths."""

import argparse
import os

from .protocol import CONFIG, SEED


def main():
    parser = argparse.ArgumentParser(prog="patientrsi", description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    p = stages.add_parser("validate", help="test a judge on constructed replies with known labels")
    p.add_argument("judge", choices=CONFIG["judges"])
    p.add_argument("--fraction", type=float, default=0.4)
    p = stages.add_parser("preferences", help="draw replies of the untrained policy and let the judge pick pairs")
    p.add_argument("--fraction", type=float, default=0.4)
    p = stages.add_parser("train")
    p.add_argument("method", choices=("sft", "dpo", "similarity", "reaction", "identity", "longer", "unchecked", "kl"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--smoke", action="store_true", help="two updates, in a folder of their own")
    p.add_argument("--judge", choices=CONFIG["judges"], help="another training judge than the policy's own base")
    p = stages.add_parser("merge", help="merged-SEED, the reaction and the identity update of one seed")
    p.add_argument("names", nargs="+")
    for stage in ("generate", "read"):
        p = stages.add_parser(stage)
        p.add_argument("policies", nargs="+")
        p.add_argument("--split", choices=("dev", "test"), default="test")
        p.add_argument("--part", choices=("core", "slots"), default="core")
        p.add_argument("--fraction", type=float, default=0.5)
        if stage == "read":
            p.add_argument("--judge", choices=CONFIG["judges"], default=CONFIG["test_judge"])
    args = vars(parser.parse_args())
    stage, gpu = args.pop("stage"), os.environ.get("CUDA_VISIBLE_DEVICES")
    if stage == "validate":
        from .validate import validate

        validate(args["judge"], gpu, args["fraction"])
    elif stage == "preferences":
        from .data import preferences

        preferences(gpu, args["fraction"])
    elif stage == "train":
        from .train import train

        train(**args)
    elif stage == "merge":
        from .merge import merge

        for name in args["names"]:
            merge(name)
    elif stage == "generate":
        from .evaluate import generate

        generate(**args)
    else:
        from .evaluate import read

        read(args["policies"], args["split"], args["part"], args["judge"], gpu, args["fraction"])
