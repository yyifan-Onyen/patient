"""Independently check the training/evaluation disagreement and attribution.

Use only complete survey-comparison runs. The short uniform and vanilla
draws are not statistically independent.
"""

import itertools
from collections import Counter

from . import freeze, horizon, trajectory
from .assessment import identity
from .sample import OUT


def audit():
    mismatches = []
    activity = {}
    n = 0
    prefixes = {}
    for mode, b, t in itertools.product(horizon.MODES, horizon.SIZES, horizon.TRIALS):
        same = freeze.load(horizon.filename(b, mode, t))
        assert same["program"] == identity(horizon.__file__)
        assert same["exact_prefix"] and all(same["exact_model"])
        prefixes[f"{mode}-{b}-{t}"] = dict(
            changes=same["norms"]["relative"], additional=same["gradients"], agrees=same["agreement"]
        )
        for arm in ("paired", "shuffle", "uniform", "vanilla"):
            name = f"{mode}-{b}-{arm}-{t}"
            path = OUT / "trajectories" / f"{name}.json"
            record = freeze.load(path)
            stats = record["stats"]
            assert stats["feedback"] == 32768
            n += stats["n"]
            activity[name] = dict(
                transcript=identity(str(path)),
                steps=stats["gradient_steps"],
                last=stats["last_gradient"],
                yes=int(stats["tail_yes"] * 2048),
                silence=stats["longest_no_grad"],
            )
            found = 0
            for j, step in enumerate(record["steps"]):
                if step["disagree"] == 0:
                    continue
                data = freeze.load(OUT / name / f"draw-{j:03d}.json")
                for k, (i, text, end, reward, _, _) in enumerate(data["samples"]):
                    r = trajectory.train()[i]
                    g, _ = trajectory.turn_score(text, end, r, mode)
                    if g["hit"] != reward:
                        found += 1
                        mismatches.append(
                            dict(
                                name=name,
                                step=j + 1,
                                sample=k + 1,
                                output=text,
                                target=r["target"],
                                claim=r["claim"],
                                online=reward,
                                checked=g["hit"],
                            )
                        )
            assert found == stats["disagree"]
    collapse = Counter()
    for name, r in activity.items():
        if name.startswith("base-") and r["yes"] == 2048:
            collapse[name.split("-")[1]] += 1
    result = dict(
        online=n,
        arms=activity,
        disagreements=mismatches,
        affirmative=collapse,
        prefixes=prefixes,
        code=identity(__file__),
    )
    freeze.commit(OUT / "audit-all-48.json", result)
    print(n, len(prefixes), len(activity), collapse, mismatches, freeze.hashof(result))


if __name__ == "__main__":
    audit()
