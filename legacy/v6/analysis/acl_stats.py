"""Patient-level evaluation, paired bootstrap, and controlled wording diagnostics."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ocd_bench import metrics
from ocd_bench.spec import FAMILIES, NULL, direction
from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.protocol import CONFIG, ROOT, K

from .rephrasing import match, scores


def locate(name):
    """Run folder and policy of "policy" or "run/policy". Runs of the same protocol share one bank and layout."""
    run, _, policy = name.rpartition("/")
    return (Path(CONFIG["paths"]["runs"]) / run if run else ROOT), policy


def evaluation(split, name, part):
    root, policy = locate(name)
    return root / "evaluation" / split / policy / part


def read_part(split, name, part, protocol, n=None):
    folder = evaluation(split, name, part) / protocol
    if n is not None:
        folder = folder / f"first{n}"
    meta = read_json(folder / "complete.json")
    rows = [r for p in sorted(folder.glob("record-*.json")) for r in read_json(p)["result"]["records"]]
    cards, items = design(split, part)
    if n is not None:
        subset = set(sorted(cards)[:n])
        items = [it for it in items if it["patient_id"] in subset]
    if len(rows) != meta["pairs"] or [r["item_id"] for r in rows] != [i["item_id"] for i in items]:
        raise ValueError(f"Incomplete coverage {folder}")
    for r, it in zip(rows, items, strict=True):
        assert r["family"] == it["family"] and r["patient_id"] == it["patient_id"]
        assert len(r["m_a"]) == len(r["m_b"]) == K and len(r["draws"]) == 2 * K
        assert r["ps"] == metrics.ps(r["m_a"], r["m_b"], direction(it["base_family"]))
    return rows


def eta(core, slots, split="dev"):
    """Two independent sets of base draws for each identical anchor, both poles."""
    bank = [r for part in ("core", "slots") for r in design(split, part)[1]]
    groups = match(bank)
    by = {r["item_id"]: r for r in core + slots}
    diff = []
    for ref, a, b in groups:
        r = by[ref["item_id"]]
        for side, anchor in [("a", a), ("b", b)]:
            repeat = by[anchor["item_id"]]
            diff.append(metrics.ps(r["m_" + side], repeat["m_a"], 1))
    if len(diff) != 2 * len(design(split, "core")[0]) * len(FAMILIES):
        raise ValueError("Expected two same-prompt redraws per contrast")
    return metrics.eta(diff)


def patients(core):
    values = defaultdict(dict)
    for r in core:
        f = r["family"]
        if f == NULL:
            continue
        pid = r["patient_id"]
        if f in values[pid]:
            raise ValueError("Expected one contrast per family and patient in v6")
        values[pid][f] = r["ps"]
    return {p: mean(row[f] for f in FAMILIES) for p, row in values.items()}


def paired(a, b, rounds=10000, seed=21):
    """Preserve seed matching. The interval covers patients conditional on these trained runs."""
    if len(a) != len(b) or not a or any(x.keys() != a[0].keys() for x in [*a, *b]):
        raise ValueError("Require paired patients and seeds")
    ids = sorted(a[0])
    delta = np.array([[x[p] - y[p] for p in ids] for x, y in zip(a, b, strict=True)])
    rng = np.random.default_rng(seed)
    draws = delta.mean(axis=0)[rng.integers(0, len(ids), (rounds, len(ids)))].mean(axis=1)
    return dict(
        delta=float(delta.mean()),
        ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        per_seed=delta.mean(axis=1).tolist(),
        n=len(ids),
        rounds=rounds,
    )


def text_stats(core):
    seen = defaultdict(set)
    unique = []
    texts = []
    for r in core:
        for i in (0, K):
            branch = [x.strip() for x in r["draws"][i : i + K]]
            unique.append(len(set(branch) - {""}))
            for text in branch:
                if text:
                    seen[text].add(r["patient_id"])
                texts.append(text)
    return dict(
        distinct=mean(unique),
        copy=mean(len(seen[t]) >= 3 for t in texts),
        words=mean(len(t.split()) for t in texts),
        empty=mean(not t for t in texts),
    )


def summary(core, threshold, slots=None, split="dev"):
    rows = core + (slots or [])
    faithful = [b for r in rows for b in r["faithful"]]
    out = dict(
        DA=metrics.da(core),
        **metrics.family_ps(core),
        OR=metrics.over_reaction(rows, threshold),
        OR_core=metrics.over_reaction(core, threshold),
        F=1 - mean(faithful) if faithful else None,
        audits=len(faithful),
        valid=mean(
            stop == "stop" and bool(txt) for r in rows for txt, stop in zip(r["draws"], r["finishes"], strict=True)
        ),
        **text_stats(rows),
    )
    for f, s in metrics.side_means(core).items():
        out.update({f + "_" + k: v for k, v in s.items()})
    out["per_patient"] = patients(core)
    assert abs(out["DA"] - mean(out["per_patient"].values())) < 1e-9
    if slots:
        bank = [r for part in ("core", "slots") for r in design(split, part)[1]]
        groups = match(bank)
        x = scores(groups, rows, K)
        assert len(groups) == len(out["per_patient"]) * 6
        assert abs(x[:, 0].mean() - out["DA"]) < 1e-9
        out["redraw"] = float(x[:, 1].mean())
        out["rephrase"] = float(x[:, 2].mean())
        out["invariance_delta"] = float((x[:, 2] - x[:, 1]).mean())
        out["OR_slot"] = metrics.over_reaction(slots, threshold)
        by = defaultdict(list)
        for (it, _, _), triple in zip(groups, x, strict=True):
            by[it["patient_id"]].append(float(triple[2] - triple[1]))
        out["delta_by_patient"] = {p: mean(v) for p, v in by.items()}
    return out


def aggregate(runs):
    if not runs:
        raise ValueError("No runs")
    return {
        key: dict(mean=mean(values), sd=stdev(values) if len(values) > 1 else None)
        for key in runs[0]
        if all(isinstance(r.get(key), (float, int)) for r in runs)
        for values in [[r[key] for r in runs]]
    }


def subsamples(rows, sizes=(1, 2, 4, 8), reps=128):
    """K sensitivity by sampling without replacement within each side of each contrast."""
    rng = np.random.default_rng(CONFIG["seed"])
    logits = np.array(
        [
            [[metrics.compare(x, y, direction(r["family"])) for y in r["m_b"]] for x in r["m_a"]]
            for r in rows
            if r["family"] != NULL
        ]
    )
    results = {}
    for k in sizes:
        values = []
        for _ in range(reps if k < K else 1):
            left, right = rng.random((2, len(logits), K)).argsort(axis=2)[:, :, :k]
            values.append(
                float(logits[np.arange(len(logits))[:, None, None], left[:, :, None], right[:, None, :]].mean())
            )
        results[k] = dict(mean=mean(values), sd=stdev(values) if k < K else 0.0)
    return results


def diversity_by_side(core):
    """Per-family text support, unweighted across patients."""
    return {
        f: [mean(len(set(r["draws"][s : s + K]) - {""}) for r in core if r["family"] == f) for s in (0, K)]
        for f in FAMILIES
    }
