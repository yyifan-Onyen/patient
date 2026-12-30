"""Prespecified family tests for the two-memo challenge."""

import argparse
import itertools

import numpy as np
from scipy.stats import binomtest

from . import memo_metrics as met
from .assessment import identity
from .freeze import commit, hashof

study = met.study
policy = met.policy
m = met.m
FOLDER = study.ROOT / "tests"
FAMILY = tuple(itertools.product(study.SIZES, policy.MEASURES, policy.CONTRASTS))
assert len(FAMILY) == 40


def adjust(prob):
    x = np.asarray(prob, dtype=float)
    assert np.all((x >= 0) & (x <= 1))
    idx = np.argsort(x, kind="stable")
    result = np.empty_like(x)
    result[idx] = np.minimum(1, np.maximum.accumulate(x[idx] * np.arange(len(x), 0, -1)))
    return result.tolist()


def exact(nplus, nminus):
    return binomtest(nplus, nplus + nminus, 0.5).pvalue if nplus + nminus else 1.0


def simulations(x, families, n, seed):
    assert len(families) == len(x)
    groups = [np.flatnonzero(families == f) for f in m.FAMILIES]
    assert set(families) == set(m.FAMILIES)
    rng = np.random.default_rng(seed)
    assert len(set(map(len, groups))) == 1
    mean = x.mean(0)
    draws = np.zeros((n, x.shape[1]), dtype=float)
    for subset in groups:
        k = len(subset)
        freq = rng.multinomial(k, np.ones(k) / k, size=n)
        draws += freq @ x[subset] / len(x)
    sd = draws.std(0, ddof=1)
    varying = np.stack([np.ptp(x[z], axis=0) > 0 for z in groups]).any(0)
    assert np.all(sd[varying] > 0)
    peak = np.max(abs((draws[:, varying] - mean[varying]) / sd[varying]), axis=1, initial=0.0)
    critical = float(np.quantile(peak, 0.95, method="higher"))
    bounds = np.clip(np.column_stack([mean - sd * critical, mean + sd * critical]), -1.0, 1.0)
    # Retain the exact registered bands, including zero bootstrap variance.
    # A distribution-free check covers each of the finite set of contrasts
    # even when a bootstrap band degenerates. x is bounded in [-1,1].
    width = float(np.sqrt(2 * np.log(2 * x.shape[1] / 0.05) / len(x)))
    safe = np.clip(np.column_stack([mean - width, mean + width]), -1.0, 1.0)
    table = []
    for j, values in enumerate(x.T):
        win = int((values > 0).sum())
        loss = int((values < 0).sum())
        table.append(
            dict(
                wins=win,
                losses=loss,
                ties=len(x) - win - loss,
                differences={f: int(values[z].sum()) for f, z in zip(m.FAMILIES, groups, strict=True)},
                avg=float(mean[j]),
                se=float(sd[j]),
                flat=not bool(varying[j]),
                interval=bounds[j].tolist(),
                finite=safe[j].tolist(),
                p=exact(win, loss),
                pointwise=np.quantile(draws[:, j], [0.025, 0.975]).tolist(),
            )
        )
    for row, p in zip(table, adjust([d["p"] for d in table]), strict=True):
        row["adjusted"] = p
    return dict(cutoff=critical, guard=width, n=n, seed=seed, size=len(x), contrasts=table)


def differences(records):
    mat = []
    for b, measure, other in FAMILY:
        z = records[b]
        assert list(z["meta"]["columns"]) == list(met.METHODS)
        y = np.array(z["subjects"][measure]["success"], dtype=int)
        assert y.shape[1] == 85 and np.isin(y, [0, 1]).all()
        lhs = y[:, met.METHODS.index(met.PRIMARY)]
        rhs = y[:, met.METHODS.index(other)]
        mat.append(lhs - rhs)
    return np.stack(mat, axis=1)


def report(part):
    records = {b: met.analyze(part, b, study.MAIN) for b in study.SIZES}
    families, people = met.split_source(part)
    assert all(z["meta"]["subjects"] == people for z in records.values())
    x = differences(records)
    result = simulations(x, families, study.PASSES, study.SEED)
    for (b, measure, k), row in zip(FAMILY, result["contrasts"], strict=True):
        row.update(size=b, endpoint=measure, control=k)
        assert row["wins"] - row["losses"] == (
            records[b]["stats"][measure]["rates"][met.PRIMARY]["n"] - records[b]["stats"][measure]["rates"][k]["n"]
        )
        print(
            part,
            b,
            measure,
            k,
            row["wins"],
            row["losses"],
            *(round(v * 100, 2) for v in [row["avg"], *row["interval"]]),
            "Holm",
            round(row["adjusted"], 5),
        )
    result.update(
        plan=study.lock(),
        split=part,
        records={str(b): hashof(r) for b, r in records.items()},
        implementation=identity(__file__),
    )
    dest = FOLDER / part / f"{hashof(result)}.json"
    commit(dest, result)
    print(hashof(result), result["cutoff"], result["guard"])
    return result


def test():
    family = np.repeat(np.array(m.FAMILIES), 20)
    n = len(family)
    x = np.zeros((n, len(FAMILY)), dtype=int)
    x[:11, 0] = 1
    x[:16, 1] = -1
    x[:12, 2] = 1
    x[12:24, 2] = -1
    x[:, 3] = 1
    x[:20, 4] = -1
    z = simulations(x, family, 5000, 619)
    alt = simulations(-x, family, 5000, 619)
    np.testing.assert_allclose(adjust([0.03, 0.002, 0.25, 0.002]), [0.06, 0.008, 0.25, 0.008])
    for i, (r, q) in enumerate(zip(z["contrasts"], alt["contrasts"], strict=True)):
        assert r["wins"] == q["losses"] and r["losses"] == q["wins"]
        assert r["adjusted"] == q["adjusted"] and r["avg"] == -q["avg"]
        np.testing.assert_allclose(r["interval"], np.negative(q["interval"][::-1]))
        assert r["flat"] == (i >= 3)
        assert r["finite"][0] <= r["avg"] <= r["finite"][1]
    v = z["contrasts"]
    assert v[0]["p"] == 2.0**-10 and v[1]["p"] == 2.0**-15 and v[2]["p"] == 1.0
    assert v[3]["interval"] == [1.0, 1.0] and v[3]["finite"][0] < 0.99
    assert v[4]["avg"] == -0.25 and v[4]["interval"] == [-0.25, -0.25]
    print("40 simultaneous bands, 4-family balance and paired tests passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("checks", *m.N))
    a = p.parse_args()
    if a.mode == "checks":
        test()
    else:
        report(a.mode)
