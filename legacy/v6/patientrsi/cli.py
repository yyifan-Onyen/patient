"""The single v6 training and evaluation CLI."""

import argparse

from .protocol import SEEDS
from .train import METHODS, train


def main(argv=None):
    parser = argparse.ArgumentParser(prog="patientrsi", description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    p = commands.add_parser("train")
    p.add_argument("method", choices=METHODS)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--micro", type=int)
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--tag")
    p = commands.add_parser("generate")
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--parts", nargs="+", choices=["core", "slots", "persona"], default=["core", "slots"])
    p.add_argument("--fraction", type=float, default=0.35)
    commands.add_parser("prepare")
    p = commands.add_parser("traits")
    p.add_argument("names", nargs="+", help="run/name, e.g. acl21/base")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--fraction", type=float, default=0.50)
    p = commands.add_parser("score")
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--parts", nargs="+", choices=["core", "slots"], default=["core", "slots"])
    p.add_argument("--reader", choices=["J8", "J14"], default="J14")
    p.add_argument("--version", choices=["standard", "short", "direct"], default="standard")
    p.add_argument("--consistency", choices=["all", "sample", "none"], default="sample")
    p.add_argument("--fraction", type=float, default=0.60)
    p.add_argument("--n", type=int)
    args = vars(parser.parse_args(argv))
    stage = args.pop("stage")
    if stage == "train":
        train(**args)
    elif stage == "prepare":
        from .prepare import draw, preferences

        draw()
        preferences()
    elif stage == "generate":
        from .evaluate import sample_many

        sample_many(**args)
    elif stage == "traits":
        import os

        from .traits import read_many

        read_many(int(os.environ["CUDA_VISIBLE_DEVICES"]), **args)
    elif stage == "score":
        import os

        from .readout import score_many

        score_many(int(os.environ["CUDA_VISIBLE_DEVICES"] or 5), **args)
