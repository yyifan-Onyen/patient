"""External comparator set for public memory. Secondary, chosen after B.

Freeze this separate analysis before any local NatRel generations. It has
no bearing on either original family. The candidate set is reported in full
including comparisons to approaches with stronger information access.
"""

from argparse import ArgumentParser
from itertools import product

import numpy as np

from . import entry_domain as domain
from . import entry_generate as entry
from . import entry_plan as post
from . import entry_results as verify
from . import relation_archive as archive
from . import relation_run as local
from . import relation_scores as score
from . import relation_verify as grade
from . import retention as data
from . import retention_lock as parent
from .freeze import commit, hashof, load

FITS = ("bridge", "match", "cue", "weave", "inline", "both", "bridge-field")
SETTINGS = {
    "bridge": "context",
    "match": "mapping",
    "cue": "list",
    "weave": "list",
    "inline": "list",
    "both": "list",
    "bridge-field": "extra",
}
ROOT = data.HERE / "contrast"
EXTERNAL = "9291ab9aae01eb5ba6bd0362331ba50fec12d7e788eef92386ba86a38c13fade"
SAMPLES = 20_000
SEED = 1134897


def groups(part, pairs):
    mix = {}
    index = []
    for pair in pairs:
        left, right = ({q["fact_id"]: q for q in pair[h]["questions"]} for h in data.BRANCHES)
        assert left.keys() == right.keys() and len(left) == 4
        active = set()
        for k, q in left.items():
            assert domain.render(pair, q) == domain.render(pair, right[k])
            changed = q["intervention_target"] == "changed"
            assert changed == (q["gold"] != right[k]["gold"])
            assert q["intervention_target"] == right[k]["intervention_target"]
            assert q["relation"] == right[k]["relation"]
            if changed:
                active.add(q["relation"])
        (axis,) = active
        index.append(axis)
    mix["field"] = index
    if part == "nat":
        mix["theme"] = [p["theme"] for p in pairs]
    assert len(set(index)) == (2 if part == "B" else 8)
    if part == "nat":
        assert len(set(mix["theme"])) == 12
    return mix


def competitors(part, b):
    labels = grade.official(b, part)[1]
    assert "full" in labels and "carry" in labels
    allowed = [m for m in labels if m not in ("text", "cached_text", "mapping_text", "full")]
    assert set(allowed) >= {"carry", "snapkv_head", "snapkv_head_noS", "snapkv_head_fullS"}
    bounded = ["published/" + m for m in allowed] + ["carry"]
    opt = ["published/mapping_text"] if "mapping_text" in labels else []
    return dict(retained=bounded, extra=[*opt, "published/full"])


def spec():
    raw = load(data.HERE / "analysis" / "archive" / f"{EXTERNAL}.json")
    assert hashof(raw) == EXTERNAL
    assert raw["script"] == data.identity(archive.__file__)
    labels = parent.FIRST + parent.SECOND + entry.WRITERS + entry.READERS
    assert set(FITS) <= set(labels)
    panels = {s: groups(s, data.rows(s)) for s in parent.SPLITS}
    return dict(
        authors=EXTERNAL,
        after=post.verify(),
        earlier=parent.check(),
        comparisons={s: {str(b): competitors(s, b) for b in parent.SIZES} for s in parent.SPLITS},
        groups=panels,
        candidate=list(FITS),
        input=SETTINGS,
        seed=SEED,
        draws=SAMPLES,
        programs={k: data.identity(v.__file__) for k, v in dict(external=archive, grade=grade, results=verify).items()},
        source=data.identity(__file__),
        context="After seeing local controlled readings and the public records at both sizes. "
        "Before any local neural readings on NatRel. Public labels and rule baselines known. "
        "Supplementary estimates only. Neither this family nor B is a confirmatory critical test.",
        rule="Changed dual recovery. Report all seven frozen readers against the maximal mean "
        "among published query-independent state baselines and local CarryKV, per size and set. "
        "Use shared bootstrap draws over whole pairs with a simultaneous band across all stated "
        "comparisons per set. Include full history and B explicit mappings as separate references. "
        "Projection by minima gives bounds against the best baseline. Paired differences across "
        "fields and omissions of one theme or field at a time are descriptive only. "
        "The explicit table changes visible information. The field reader keeps extra IDs.",
    )


def lock(new=False):
    doc = spec()
    if new:
        assert not (local.LOCATION / "nat").exists() and not entry.HERE.exists()
        assert not (ROOT / "plan.json").exists()
        commit(ROOT / "plan.json", doc)
    assert hashof(load(ROOT / "plan.json")) == hashof(doc)
    return hashof(doc)


def sensitivity(delta, partition):
    """Report all strata. No resampling of individual prompts."""
    out = {}
    for k, fields in partition.items():
        assert len(fields) == len(delta)
        table = {}
        for category in sorted(set(fields)):
            mask = np.asarray([x == category for x in fields])
            assert 0 < mask.sum() < len(delta)
            table[category] = dict(n=int(mask.sum()), here=float(delta[mask].mean()), omit=float(delta[~mask].mean()))
        mean = sum(v["n"] * v["here"] for v in table.values()) / len(fields)
        assert abs(mean - delta.mean()) < 1e-10
        omitted = [v["omit"] for v in table.values()]
        out[k] = dict(
            items=table,
            balanced=float(np.mean([v["here"] for v in table.values()])),
            omission=[min(omitted), max(omitted)],
        )
    return out


def projection(prediction, values, rows, partition):
    """The baseline is one method across the dataset. Never choose by row."""
    gap = {k: float(values[k].mean()) for k in rows}
    best = max(gap.values())
    winners = [k for k in rows if abs(gap[k] - best) < 1e-12]
    # Simultaneous intervals for all differences imply intervals for the minimum.
    low = min(lo for d, lo, hi in rows.values())
    high = min(hi for d, lo, hi in rows.values())
    point = min(d for d, lo, hi in rows.values())
    assert low <= point + 1e-10 and high + 1e-10 >= point
    for k, (d, lower, upper) in rows.items():
        assert abs(d - (prediction - values[k]).mean()) < 1e-10
        assert lower <= d + 1e-10 and upper >= d - 1e-10
    assert all(abs(rows[k][0] - point) < 1e-10 for k in winners)
    return dict(
        top=best,
        labels=winners,
        point=point,
        limits=[low, high],
        sensitivity={k: sensitivity(prediction - values[k], partition) for k in winners},
    )


def panel(targets, sets, partition):
    tests = []
    for b in parent.SIZES:
        arms = sets[str(b)]
        tests.extend((f"{b}/{m}", f"{b}/{k}") for m, k in product(FITS, arms["retained"] + arms["extra"]))
    assert len(set(tests)) == len(tests)
    analysis = score.bootstrap(targets, SEED, SAMPLES, tests)
    bounds = {}
    for d, (lo, hi) in zip(analysis["differences"], analysis["coverage"]["0.975"]["limits"], strict=True):
        bounds[(d["a"], d["b"])] = (d["mean"], lo, hi)
    results = {}
    for b in parent.SIZES:
        arms = sets[str(b)]
        for m in FITS:
            key = f"{b}/{m}"
            retained = {k: bounds[key, f"{b}/{k}"] for k in arms["retained"]}
            refs = {k: targets[f"{b}/{k}"] for k in retained}
            z = projection(targets[key], refs, retained, partition)
            point = float(targets[key].mean())
            assert abs(z["point"] - point + z["top"]) < 1.0e-10
            extra = {k: list(bounds[key, f"{b}/{k}"]) for k in arms["extra"]}
            results[key] = dict(score=point, gap=z, extra=extra)
    return dict(inference=analysis, results=results)


def assemble(part):
    version = lock()
    plan = load(ROOT / "plan.json")
    pairs = data.rows(part)
    observed = {}
    stamp = {}
    for b in parent.SIZES:
        base = grade.reference(b, part, pairs)
        measures = {"published/" + k: t for k, t in base.items()}
        older = {}
        for names in parent.NETWORKS:
            cols, trace = score.arrays(b, part, names, pairs)
            older[",".join(names)] = trace["signatures"]
            measures.update(cols)
        updated, checks = verify.evaluate(b, part, pairs)
        for key, col in updated.items():
            label = key.split("/", 1)[1]
            if label in measures:
                np.testing.assert_array_equal(measures[label], col)
            measures[label] = col
        stamp[str(b)] = dict(
            earlier=older, later=checks["inputs"], digest=hashof({k: t.tolist() for k, t in measures.items()})
        )
        observed.update({f"{b}/{k}": grade.measures(t)["changed"] for k, t in measures.items()})
    record = panel(observed, plan["comparisons"][part], plan["groups"][part])
    record.update(part=part, plan=version, runs=stamp)
    path = ROOT / part / f"{hashof(record)}.json"
    commit(path, record)
    print(path)
    return record


def checks():
    from itertools import product

    rng = np.random.default_rng(371)
    doc = spec()
    for part in parent.SPLITS:
        groups_ = doc["groups"][part]
        settings = doc["comparisons"][part]
        n = len(groups_["field"])
        trial = {}
        for b in parent.SIZES:
            keys = settings[str(b)]
            for k in keys["retained"] + keys["extra"] + list(FITS):
                trial[f"{b}/{k}"] = rng.integers(3, size=n) / 2
            trial[f"{b}/bridge"] = trial[f"{b}/published/carry"].copy()
        record = panel(trial, settings, groups_)
        assert len(record["results"]) == 14
        assert all(hashof(x) for x in record["results"].values())
        print(part, record["inference"]["tests"], hashof(record))
    # Enumerate every discrete endpoint to verify the projection in the
    # presence of a tie and two methods with partially overlapping intervals.
    y = np.array([0.0, 1.0])
    baseline = dict(x=np.array([0.0, 1.0]), z=np.array([1.0, 0.0]))
    partition = {"test": ["one", "two"]}
    for lo, hi in product((-0.2, -0.1, 0.0), (0.1, 0.2, 0.5)):
        d = dict(x=(0.0, lo, 0.2), z=(0.0, -0.4, hi))
        out = projection(y, baseline, d, partition)
        possibilities = [min(a, b) for a, b in product((lo, 0.2), (-0.4, hi))]
        assert out["limits"] == [min(possibilities), max(possibilities)]
        assert out["labels"] == ["x", "z"]
    print("Passed projection and group checks", hashof(doc))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=(*parent.SPLITS, "check", "verify", "register"))
    a = p.parse_args()
    if a.action == "check":
        checks()
    elif a.action in ("verify", "register"):
        print(lock(a.action == "register"))
    else:
        doc = assemble(a.action)
        for name, row in doc["results"].items():
            result = row["gap"]
            print(
                name, *(round(100 * x, 2) for x in [row["score"], result["point"], *result["limits"]]), result["labels"]
            )
