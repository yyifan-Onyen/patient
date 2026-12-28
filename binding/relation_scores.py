"""Reassemble and compare the registered CarryKV follow-up by history pair.

Use by physical replicas independent of accelerator and restart order.
Ground-truth values only enter an independent audit of final outputs.
"""

import argparse
from collections import Counter

import numpy as np

from . import relation_lookup as rules
from . import relation_run as runs
from . import relation_verify as grading
from . import retention as data
from . import retention_lock as plan
from .freeze import commit, hashof, load


def records(b, split, methods, pairs):
    choices = []
    for path in (runs.LOCATION / split / str(b)).glob("*/manifest.json"):
        man = load(path)
        if tuple(man["methods"]) != methods:
            continue
        execu = man["execution"]
        assert path.parent.name == hashof(man) and man["split"] == split
        assert execu["assets"] == data.verify() and execu["size"] == b
        assert man["code"] == runs.version()
        assert execu["weights"] == data.identity(str(data.attest(str(b))))
        assert execu["backend"] == ("cpu" if split == "dev" else "cuda")
        choices.append(path.parent)
    if len(choices) != 1:
        raise FileNotFoundError((b, split, methods, choices))
    path = choices[0]
    items = []
    for i, pair in enumerate(pairs):
        record = load(path / f"{i:04d}.json")
        assert record["index"] == i and record["pair"] == hashof(pair)
        if split != "dev":
            assert record["hardware"]["gpu"] in ("4", "5", "6", "7")
        assert record["joint"] == data.joint(record["result"], methods)
        for branch in data.BRANCHES:
            out = record["result"][branch]
            trace = out["trace"]
            for k in methods:
                assert 0 < trace["lengths"][k] <= trace["budget"]
                if k not in runs.TEXT:
                    assert trace["lengths"][k] == trace["budget"]
            for q in out["tests"]:
                assert set(q["methods"]) == set(methods)
                assert all(len(x["tokens"]) <= 16 for x in q["methods"].values())
        items.append(record)
    assert len(list(path.glob("[0-9]*.json"))) == len(items)
    return items, path.name


def arrays(b, split, methods, pairs):
    items, folder = records(b, split, methods, pairs)
    lengths = Counter()
    n_out = Counter()
    raw = {}
    cols = {m: grading.tensor(items, pairs, m) for m in methods}
    time = Counter()
    for item in items:
        for h in data.BRANCHES:
            row = item["result"][h]
            tr = row["trace"]
            lengths.update(tr["lengths"])
            lengths.update(dict(budget=tr["budget"], history=tr["n"], prefix=tr["p"]))
            time.update(dict(capture=tr["sec"], question=row["sec"]))
            for ref in row["tests"]:
                for m in methods:
                    tokens = ref["methods"][m]["tokens"]
                    n_out[m] += len(tokens)
                    raw.setdefault(m, []).append(tokens)
    n = 2 * len(pairs)
    cost = dict(
        manifest=folder,
        signatures=hashof(items),
        lengths={k: v / n for k, v in lengths.items()},
        times=dict(time),
        generated={k: v / (n * 4) for k, v in n_out.items()},
        identical=raw["match"] == raw["nearest"] if "nearest" in methods else None,
    )
    return cols, cost


def compare(split):
    neural = [(f"{b}/{x}", f"{b}/{y}") for b in plan.SIZES for x, y in plan.COMPARISONS]
    rules = [(f"lookup/{x}", f"lookup/{y}") for x, y in plan.LOOKUPS]
    assert split in plan.SPLITS and len(neural) == 14 and len(rules) == 4
    return neural + rules


def bootstrap(measures, seed, n, jobs):
    """Max of absolute centered bootstrap statistics, common resamples.

    Constant pair differences have a degenerate bootstrap. Bound the risk of
    departing from the observed value on a new pair by inverting the event
    of zero departures. Union bound over all contrasts and all five possible
    constant values. This finite-sample family is also reported separately.
    An additional union with the bootstrap family splits alpha in half.
    """
    x = np.array([measures[a] - measures[b] for a, b in jobs]).T
    k, m = x.shape
    assert k > 1 and x.shape == (k, len(jobs)) and np.isin(x, [-1, -0.5, 0, 0.5, 1]).all()
    mu = x.mean(0)
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0, n, 500):
        freq = rng.multinomial(k, np.ones(k) / k, size=min(n - i, 500))
        samples.append(freq @ x / k)
    draws = np.concatenate(samples)
    sd = draws.std(0, ddof=1)
    nonflat = np.ptp(x, axis=0) > 0
    assert np.all(sd[nonflat] > 0)
    z = (draws[:, nonflat] - mu[nonflat]) / sd[nonflat]
    peak = np.max(abs(z), axis=1, initial=0.0)
    ci = {}
    for conf in (0.95, 0.975):
        cut = float(np.quantile(peak, conf, method="higher"))
        error = 1 - ((1 - conf) / (5 * m)) ** (1 / k)
        lo = np.where(nonflat, mu - sd * cut, mu - error * (mu + 1))
        hi = np.where(nonflat, mu + sd * cut, mu + error * (1 - mu))
        ci[str(conf)] = dict(critical=cut, escape=error, limits=np.clip(np.column_stack((lo, hi)), -1, 1).tolist())
    stats = []
    for j, (a, b) in enumerate(jobs):
        wins, ties, losses = [int(t.sum()) for t in (x[:, j] > 0, x[:, j] == 0, x[:, j] < 0)]
        stats.append(
            dict(
                a=a,
                b=b,
                wins=wins,
                ties=ties,
                losses=losses,
                table=np.bincount((x[:, j] * 2 + 2).astype(int), minlength=5).tolist(),
                mean=float(mu[j]),
                sd=float(sd[j]),
                individual=np.quantile(draws[:, j], [0.025, 0.975]).tolist(),
                constant=not bool(nonflat[j]),
            )
        )
    return dict(pairs=k, tests=m, n=n, seed=seed, differences=stats, coverage=ci)


def parity(t, u):
    assert t.shape == u.shape
    return dict(
        answers=int(np.count_nonzero(t != u)),
        joint=int(np.count_nonzero(t.prod(1) != u.prod(1))),
        changed=int(np.count_nonzero(t.prod(1)[:, :2] != u.prod(1)[:, :2])),
    )


def analyze(split):
    signature = plan.check()
    pairs = data.rows(split)
    results, costs, archive, parities = {}, {}, {}, {}
    for b in plan.SIZES:
        for names in plan.NETWORKS if split != "dev" else (("match", "given"),):
            ts, cost = arrays(b, split, names, pairs)
            results.update({f"{b}/{k}": v for k, v in ts.items()})
            costs[f"{b}/{'-'.join(names)}"] = cost
        if split != "dev":
            records = grading.reference(b, split, pairs)
            parities[str(b)] = parity(results[f"{b}/carry"], records["carry"])
            archive[str(b)] = {k: grading.summarize(x) for k, x in records.items()}
    if split != "dev":
        items = grading.symbolic(split)
    else:
        stored = load(rules.ROOT / split / f"{plan.DEV}.json")
        assert hashof(stored) == plan.DEV
        items = [stored["pairs"][str(j)] for j in range(data.COUNT[split])]
    for m in rules.METHODS:
        results["lookup/" + m] = grading.tensor(items, pairs, m)
    estimates = {k: grading.summarize(t) for k, t in results.items()}
    measure = {k: grading.measures(t)["changed"] for k, t in results.items()}
    for k, stats in estimates.items():
        print(split, k, *(round(v * 100, 3) for v in stats.values()))
    tests = [(f"{b}/match", f"{b}/given") for b in plan.SIZES] if split == "dev" else compare(split)
    inference = bootstrap(measure, plan.SEED, plan.N, tests)
    for d, lim in zip(inference["differences"], inference["coverage"]["0.95"]["limits"], strict=True):
        print(d["a"], d["b"], *(round(100 * v, 2) for v in [d["mean"], *lim]), d["constant"])
    info = dict(
        source=signature,
        split=split,
        costs=costs,
        parity=parities,
        scores=estimates,
        archive=archive,
        inference=inference,
        code=data.identity(__file__),
        checks=data.identity(grading.__file__),
    )
    key = hashof(info)
    commit(data.HERE / "analysis" / split / f"{key}.json", info)
    print(key, flush=True)
    return info


def checks():
    x = np.array([[1, 0, 1, 1], [1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=float)
    bank = dict(a=x[:, 0], b=x[:, 1], c=x[:, 2], d=x[:, 3], e=1 - x[:, 2])
    values = bootstrap(bank, 1, 5000, [("a", "b"), ("a", "c"), ("c", "e"), ("b", "d"), ("e", "c")])
    diffs = values["differences"]
    assert [v["mean"] for v in diffs] == [0.5, 0, 1, 0, -1]
    assert diffs[0]["table"] == [0, 0, 2, 0, 2]
    for name, opts in values["coverage"].items():
        assert 0.0 < opts["escape"] < 1.0 and 0.0 < opts["critical"] < 5.0
        assert all(-1 <= lo <= d["mean"] <= hi <= 1 for (lo, hi), d in zip(opts["limits"], diffs, strict=True))
        assert opts["limits"][1] == [-opts["escape"], opts["escape"]]
        assert abs((1 - opts["escape"]) ** len(x) - (1 - float(name)) / 25) < 1.0e-12
    for k in ("a", "e"):
        a = bootstrap({k: bank[k]}, 2, 100, [(k, k)])
        assert a["coverage"]["0.95"]["critical"] == 0.0
    print("passed 5 bootstrap and 2 boundary cases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("checks", "dev", *plan.SPLITS))
    args = ap.parse_args()
    if args.part == "checks":
        checks()
    else:
        analyze(args.part)
