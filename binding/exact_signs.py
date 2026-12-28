"""Reconstruct the rational profile scores before an exact sign test."""

import argparse
from collections import defaultdict
from math import prod

from . import analysis, freeze
from . import score_tails as tails
from .assessment import TRIALS, identity


def column(mode, arm, b, t, part):
    folder = analysis.HERE / part / "main" / f"{mode}-{b}-{arm}-{t}"
    path = folder / f"{mode}-{t}.json"
    c = freeze.load(path)
    assert c["source"]["code"] == analysis.fingerprint()
    data = c["value"]
    assert data["trial"] == t and data["condition"] == "main"
    groups = defaultdict(dict)
    for r in data["groups"]:
        counts = [x * 8 for x in r["rates"]]
        assert len(counts) == 4 and all(0 <= v <= 8 and int(v) == v for v in counts)
        hits = prod(map(int, counts))
        assert r["joint"] == hits / 4096
        entry = groups[r["source"]]
        assert r["relation"] not in entry
        entry[r["relation"]] = hits
    assert len(groups) == (240 if part == "test" else 60)
    cells = {}
    for k, z in groups.items():
        assert len(z) == 4
        cells[k] = sum(z.values())
        assert cells[k] / (4 * 4096) == data["subjects"][k]["joint"]
    return cells, identity(str(path))


def run(part):
    analysis.verify_holdout(part)
    reference = freeze.load(analysis.HERE / part / "contrasts.json")
    output = {}
    stamps = {}
    for method in ("base", "recall"):
        tag = f"{method}/paired vs {method}/shuffle"
        summary = reference[tag]
        comparisons = {}
        for b in (4, 8):
            ref = summary[str(b)]["joint"]
            deltas = []
            for t in TRIALS:
                left, hash_a = column(method, "paired", b, t, part)
                right, hash_b = column(method, "shuffle", b, t, part)
                stamps[f"{method}-{b}-{t}"] = [hash_a, hash_b]
                assert left.keys() == right.keys()
                deltas.append([left[k] - right[k] for k in sorted(left)])
            comparisons[str(b)] = tails.audit(deltas, 4 * 4096, ref, "seeds")
        output[method] = tails.family(comparisons)
        for key, value in comparisons.items():
            assert value["mc_holm"] == summary[key]["holm"]
            print(
                method,
                key,
                value["sources"]["p"],
                value["exact_holm"],
                value["mc_holm"],
                value["trials"]["p"],
                value["same_threshold"],
                flush=True,
            )
    result = dict(part=part, methods=output, files=stamps, source=identity(tails.__file__))
    path = analysis.OUT / "exact-signs" / f"{part}.json"
    freeze.commit(path, result)
    print("exact", part, freeze.hashof(result))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("split", choices=("dev", "test"))
    run(a.parse_args().split)
