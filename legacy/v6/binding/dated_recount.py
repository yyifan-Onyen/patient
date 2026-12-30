"""Separate count checks on the stored predictions and results.

Rebuild the forced accuracy, coverage and both F scores by integer
arithmetic. Verify that the three previously published readers give
the old decisions and that day masks reconcile with the set of answers.
Reconstruct eight batches independently from their public paperwork.
"""

import numpy as np

from . import dated_cohort as env
from . import dated_lock as lock
from . import dated_predict as f
from . import dated_score as score
from . import multi_model as old
from . import multi_predict as archive
from . import multi_source as d
from .freeze import commit, hashof, load

REPEAT = {f.SAME: old.PRIMARY, f.REF: "DSNBF-direct", f.GRID: old.ATOMS + "-direct"}


def official_scores(table, stamp):
    issues = {}
    align = {}
    for b in range(-4, 0):
        record = f.retrieve(b, stamp)["result"]
        s = d.SEEDS[b]
        receipt = load(archive.OUT / s / "receipt.json")
        answer = np.asarray([d.resources().label(s, p) for p in d.resources().ids["test"]])
        assert answer.shape == (env.N, d.NQ)
        for name in f.ARMS:
            pred, kept, _ = f.arrays(record["systems"][name], env.N)
            correct = answer == pred
            saved = (kept & correct).sum(0)
            attempts = kept.sum(0)
            n = int(correct.sum())
            passes = [u / v for u, v in zip(saved, attempts, strict=True) if v > 0]
            accuracy = n / correct.size
            count = int(kept.sum())
            coverage = count / kept.size
            precision = sum(passes) / len(passes)
            macro = 5 * precision * count / (n + 4 * count)
            micro = 5 * int(saved.sum()) / (n + 4 * count)
            expected = [accuracy, coverage, precision, macro, micro]
            observed = table[name]["individual"]
            verify = [observed[k][b] for k in ("forced", "coverage", "precision", "published", "aggregated")]
            np.testing.assert_allclose(verify, expected, rtol=0, atol=1.0e-12)
            issues[(name, b)] = n
            if name in REPEAT:
                arm = REPEAT[name]
                source = load(archive.dest(s, arm))
                assert hashof(source) == receipt[arm]
                prior = source["answers"]
                align[(name, b)] = [
                    int((np.asarray(prior[key]) != value).sum()) for key, value in (("pred", pred), ("keep", kept))
                ]
    return dict(cases=len(issues), matches={f"{i}/{b}": x for (i, b), x in align.items()})


def fresh(batch, stamp):
    rows, inputs, inv, answers, days = env.obtain(batch, score=True)
    record = f.retrieve(batch, stamp)
    assert inputs == record["info"] and len(rows) == len(inv)
    original = load(score.ROOT / f"wave-{batch}.json")["table"]
    h0, h1, h2, h3 = (answers[:, k, j] for k, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    change = (h0 == h1) & (h2 == h3) & (h0 != h2)
    for key in f.ARMS:
        pred = f.arrays(record["result"]["systems"][key], env.OBS)[0][inv]
        ok = pred == answers.reshape(-1, d.NQ)
        joint = ok[::4] & ok[1::4] & ok[2::4] & ok[3::4]
        output = original[key]
        np.testing.assert_array_equal(change.sum(0), output["changed"])
        np.testing.assert_array_equal((change & joint).sum(0), output["changed_success"])
        np.testing.assert_array_equal(ok.sum(0), output["hits"])
        if key in f.LATENT:
            p = f.read(record["result"]["day"][key], days.shape, "<f4")[inv]
            for i, name in enumerate(env.DAILY):
                mask = np.ones((len(days), 30), bool)
                if name in ("second", "voluntary"):
                    mask = days[:, 0]
                if name == "deliberate":
                    mask = days[:, 3]
                if name in ("short", "outside"):
                    mask[:, :-7] = False
                pair = [int(((p[:, i] >= 0.5) == days[:, i])[mask].sum()), int(mask.sum())]
                np.testing.assert_array_equal(output["daily"][i][0], pair)
    print(batch, int(change.sum()), "all day, set and answer counts", flush=True)
    return int(change.sum())


def main():
    stamp, seal = lock.verify(), lock.sealed()
    result = load(env.OUT / "metrics.json")
    assert (stamp, seal) == (result["version"], result["receipts"])
    released = official_scores(result["official"]["scores"], stamp)
    print(released, flush=True)
    totals = {}
    for name, m in result["synthetic"]["scores"].items():
        x = m["questions"]
        trials = env.BATCHES * env.OBS * d.NQ
        solved = sum(x["hits"])
        setups = sum(x["changed"])
        both = sum(x["changed_success"])
        assert solved / trials == m["pooled"]["accuracy"] and both / setups == m["pooled"]["four"]
        for entry in m["daily"].values():
            assert entry[2][0] == entry[3][1] == entry[3][0] + entry[5][0]
            assert entry[2][1] == entry[4][1] == entry[5][1] == trials // d.NQ
        totals[name] = (solved, trials, both, setups)
    samples = [0, 1, 2, 3, 124, 125, 126, 127]
    replayed = [fresh(b, stamp) for b in samples]
    observed = dict(measures=hashof(result), official=released, totals=totals, indices=samples, counts=replayed)
    commit(env.OUT / "recount.json", observed)
    print(hashof(observed), totals[f.LOCAL])


if __name__ == "__main__":
    main()
