"""Aggregate the auxiliary three-entry task by source and by policy."""

import argparse

import numpy as np

from . import correction_graph as cg
from . import cycle_reader as exp
from . import freeze
from .assessment import identity
from .diagnostics import infer


def summarize(scores, base):
    assert scores.shape == base.shape and scores.shape[1:] == (6, 7)
    s = scores[:, :, 0]
    det = scores[:, :, 1:3]
    delta = s - base[:, :, 0]
    return dict(
        joint=float(s.mean()),
        confirmed=float(scores[:, :, 3:5].mean()),
        agreement_error=float(scores[:, :, 5:].mean()),
        corrected=float(det.mean()),
        worst=float(delta.min()),
        best=float(delta.max()),
        better=int((delta > 1e-8).sum()),
        declines=int((delta < -1e-8).sum()),
        lost_corrections=int((det + 1e-8 < base[:, :, 1:3]).sum()),
        gained_corrections=int((det > 1e-8 + base[:, :, 1:3]).sum()),
        delta_joint=infer(delta.reshape(-1, 24).mean(axis=1)),
        delta_corrected=infer((det - base[:, :, 1:3]).reshape(-1, 48).mean(axis=1)),
    )


def report(study, b, arm, part):
    claim = exp.destination(b, arm, part)
    raw = freeze.load(claim)
    reader = exp.label(b, arm)
    idx = freeze.validate(b, "core")
    assert raw["signature"] == dict(
        design=freeze.hashof(study), reader=reader, weights=idx["weights"][reader], data=part
    )
    assert raw["checked"] == 96
    rules = list(exp.families(part))
    assert len(rules) * 6 == raw["count"]
    sources = [r.source for r in rules]
    assert len(set(sources)) == len(sources) // 4
    assert all(len(set(sources[j : j + 4])) == 1 for j in range(0, len(rules), 4))
    arrays = {k: [] for k in cg.POLICIES}
    radii = []
    for family, values in zip(rules, raw["values"], strict=True):
        tables, rho = cg.adjusted(cg.probabilities(values))
        radii.extend(rho)
        for k, tab in tables.items():
            arrays[k].append(cg.outcomes(tab, family.target))
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    baseline = arrays["read"]
    assert np.all(arrays["project"][:, :, 0] + 1.0e-8 >= baseline[:, :, 0])
    for k in cg.POLICIES:
        if k != "unlocked":
            assert np.array_equal(arrays[k][:, :, 3:], baseline[:, :, 3:])

    def summaries(sel):
        return {k: summarize(v[sel], baseline[sel]) for k, v in arrays.items()}

    overall = summaries(slice(None))
    print(part, reader, len(rules) * 6, "mean eigenvalue", float(np.mean(radii)))
    for k, v in overall.items():
        d = v["delta_joint"]
        print(
            k,
            *(round(100 * v[a], 4) for a in ("joint", "corrected", "agreement_error")),
            *(round(100 * d[a], 4) for a in ("delta", "lo", "hi")),
            v["declines"],
            v["lost_corrections"],
        )
    # Source resampling for the full evaluation. Only point estimates for slices,
    # which may contain unequal numbers of families for each source.
    slices = {}
    for attr in ("level", "relation"):
        for level in sorted({getattr(r, attr) for r in rules}):
            pick = [j for j, r in enumerate(rules) if getattr(r, attr) == level]
            slices[f"{attr}-{level}"] = {k: float(v[pick, :, 0].mean()) for k, v in arrays.items()}
    trial = dict(
        parent=identity(str(claim)),
        metrics=overall,
        groups=slices,
        cost=raw["cost"],
        checked=raw["checked"],
        elapsed=raw["elapsed"],
        n=len(rules) * 6,
        minrho=min(radii),
        maxrho=max(radii),
        meanrho=float(np.mean(radii)),
    )
    freeze.commit(exp.ROOT / "report" / part / (reader + ".json"), trial)
    return trial


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, choices=exp.SIZES, required=True)
    p.add_argument("--parts", nargs="+", choices=exp.PARTS, default=exp.PARTS)
    opt = p.parse_args()
    parent = exp.register()
    for split in opt.parts:
        for a in exp.READERS:
            report(parent, opt.size, a, split)
