"""Word-pair exposure and sensitivity to dependence between case cards.

The main held-out contrasts are read only after all original receipts.
Product reweighting is used here as a secondary diagnostic.
"""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from .analysis import HERE, cached, verify_holdout
from .assessment import TRIALS, identity
from .freeze import commit, design, hashof, load
from .grid import experiment
from .overlap import describe, signatures
from .sample import OUT
from .task import cases, standard
from .transfer import observed

ROOT = OUT / "diagnostics" / "pair-exposure"
PAPER = Path("docs/paper/binding")
SPLITS = ("dev", "test")
SIZES = (4, 8)
PAIRED = (
    "base/paired",
    "base/shuffle",
    "base/exact",
    "base/vanilla",
    "recall/paired",
    "recall/shuffle",
    "recall/vanilla",
    "frozen/base",
    "frozen/recall",
)
CONTRASTS = ((0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (6, 3), (8, 7))
DRAW = 10000
SEED = 941838


def data(split):
    r = cases(split)
    assert len(r) % 4 == 0
    docs = []
    for i in range(0, len(r), 4):
        block = r[i : i + 4]
        assert len({x["group"] for x in block}) == 1
        a, b, c, d = block
        assert a["history"] == b["history"] and c["history"] == d["history"]
        assert Counter(standard(a["history"]).split()) == Counter(standard(c["history"]).split())
        q = {observed(x["turn"])[0] for x in block}
        if split in SPLITS or split == "train":
            assert q == {a["query"]} and all(signatures(x) == signatures(a) for x in block)
        words = sorted({observed(x["turn"])[1] for x in block})
        assert len(words) == 2
        docs.append(
            dict(
                key=a["group"],
                source=a["source"],
                relation=a["rel"],
                level=a["level"],
                words=words,
                pair=(a["rel"], *words),
                query=a["query"],
            )
        )
    return docs


def inspect():
    meta = describe()
    assert meta == load(OUT / "overlap.json")
    by_split = {s: data(s) for s in ("pilot", "tune", "train", *SPLITS)}
    for a, b in combinations(by_split, 2):
        assert not {x["source"] for x in by_split[a]} & {x["source"] for x in by_split[b]}
    table = {}
    for s in SPLITS:
        examples = by_split[s]
        table[s] = {}
        for universe in ("train", "prior"):
            history = (
                by_split["train"]
                if universe == "train"
                else [row for v in ("train", "tune", "pilot", "dev") if s != v for row in by_split[v]]
            )
            words = {v for x in history for v in x["words"]}
            pairs = {x["pair"] for x in history}
            claims = {(x["pair"], x["query"]) for x in history}
            full = {(x["pair"], x["query"], x["level"]) for x in history}
            flags = []
            for x in examples:
                new = len(set(x["words"]) - words)
                one = dict(
                    new=new,
                    pair=x["pair"] not in pairs,
                    query=(x["pair"], x["query"]) not in claims,
                    structure=(x["pair"], x["query"], x["level"]) not in full,
                )
                assert int(new > 0) <= one["pair"] <= one["query"] <= one["structure"]
                if universe == "train":
                    ref = meta["episodes"][s][x["key"]]
                    assert int(new > 0) == ref["new_word"] and one["pair"] == 1 - ref["pair_seen"]
                    assert one["query"] == 1 - ref["slot_pair_seen"]
                    assert one["structure"] == 1 - ref["same_structure_seen"]
                flags.append(one)
            p = [x["pair"] for x in examples]
            summary = dict(
                n=len(flags),
                relation_pair=len(set(p)),
                reused=max(Counter(p).values()),
                new_hist=[sum(y["new"] == j for y in flags) for j in range(3)],
                unobserved={k: sum(f[k] for f in flags) for k in ("pair", "query", "structure")},
            )
            table[s][universe] = dict(summary=summary, flags=flags)
            print(s, universe, summary, flush=True)
    return table


def record():
    obj = dict(
        parent=hashof(design()),
        examples=inspect(),
        definitions={
            fn: identity("binding/" + fn + ".py")
            for fn in ("novelty", "overlap", "task", "analysis", "results", "diagnostics")
        },
        outcomes="episode joint after averaging trained runs",
        sampling="product of exponential weights",
        seed=SEED,
        sizes=list(SIZES),
        methods=PAIRED,
        comparisons=CONTRASTS,
        samples=DRAW,
    )
    path = ROOT / "scope.json"
    if not path.exists():
        assert not (HERE / "test" / "contrasts.json").exists()
    commit(path, obj)
    print("Scope", hashof(obj))
    return obj


def partition(values):
    idx = {}
    code = np.array([idx.setdefault(v, len(idx)) for v in values])
    return code, len(idx)


def product_range(matrix, cards, terms):
    a, n = partition(cards)
    b, p = partition(terms)
    assert a.shape == b.shape == (len(matrix),) and matrix.ndim == 2
    rng = np.random.default_rng(SEED)
    draws = []
    for j in range(0, DRAW, 250):
        count = min(DRAW - j, 250)
        wa = rng.exponential(size=(count, n))
        wb = rng.exponential(size=(count, p))
        w = wa[:, a] * wb[:, b]
        draws.append(w @ matrix / w.sum(axis=1, keepdims=True))
    return np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).T


def run(b, split, plan):
    verify_holdout(split)
    cases_main = data(split)
    keys = [x["key"] for x in cases_main]
    cards = [x["source"] for x in cases_main]
    terms = [x["pair"] for x in cases_main]
    n = len(keys)
    series = []
    scores = load(HERE / split / f"scores-{b}.json")
    for m in PAIRED:
        columns = []
        for t in TRIALS:
            col = cached(experiment(b, m, t), split, "main")
            assert col is not None, (b, split, t, m)
            assert [y["episode"] for y in col["groups"]] == keys
            columns.append([y["joint"] for y in col["groups"]])
        mean = np.mean(columns, axis=0)
        assert abs(mean.mean() - scores["data"]["main"][m]["avg"]["joint"]) < 1.0e-10
        series.append(mean)
    matrix = np.asarray(series).T
    diffs = np.column_stack([matrix[:, i] - matrix[:, j] for i, j in CONTRASTS])
    estimates = product_range(diffs, cards, terms)
    bcounts = Counter(terms)
    repeats = np.array([1.0 / bcounts[x] for x in terms])
    assert abs(repeats.sum() - len(bcounts)) < 1.0e-9
    masks = dict(all=[True] * n)
    for group in ("train", "prior"):
        f = plan["examples"][split][group]["flags"]
        for key in ("pair", "query", "structure"):
            masks[group + "-" + key] = [x[key] for x in f]
        for j in (0, 1, 2):
            masks[group + str(j)] = [x["new"] == j for x in f]
        masks[group + "-new"] = [bool(x["new"]) for x in f]
    table = {}
    for name, mask in masks.items():
        points = np.nonzero(mask)[0]
        if not len(points):
            table[name] = dict(n=0)
            continue
        table[name] = dict(
            n=len(points),
            profiles=len({cards[i] for i in points}),
            outcomes=dict(zip(PAIRED, matrix[points].mean(axis=0).tolist(), strict=True)),
            relations=[sum(cases_main[i]["relation"] == j for i in points) for j in range(4)],
        )
    offsets = {}
    for h, (i, j) in enumerate(CONTRASTS):
        label = PAIRED[i] + " vs " + PAIRED[j]
        point = diffs[:, h].mean()
        base = scores["comparisons"].get(label, {}).get("main_joint", {})
        if base:
            assert abs(base["delta"] - point) < 1.0e-11
        offsets[label] = dict(
            delta=float(point), pairs=float(np.average(diffs[:, h], weights=repeats)), bounds=estimates[h].tolist()
        )
        print(b, label, *(round(100 * v, 2) for v in (point, offsets[label]["pairs"], *estimates[h])))
    z = dict(size=b, split=split, plan=hashof(plan), source=hashof(keys), contrasts=offsets, subgroups=table)
    commit(ROOT / f"{split}-{b}.json", z)
    return z


def line(keys):
    return " & ".join(keys) + r"\\"


def tex(z, split):
    s = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{4}{c}{Qwen3-4B}&\multicolumn{4}{c}{Qwen3-8B}\\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        line(["Episodes", "Count"] + ["Direct", "Shuffle", "Recall", "Vanilla"] * 2),
        r"\midrule",
    ]
    for i, (k, name) in enumerate(
        (
            ("all", "All"),
            ("train0", "Both seen"),
            ("train1", "One new"),
            ("train2", "Both new"),
            ("train-pair", "New pair"),
            ("prior-pair", "New after dev." if split == "test" else "New after tuning"),
        )
    ):
        if i in (1, 4):
            s.append(r"\addlinespace[2pt]")
        y = [r["subgroups"][k] for r in z]
        assert y[0]["n"] == y[1]["n"]
        seq = [name, str(y[0]["n"])]
        for item in y:
            for j in (0, 1, 4, 6):
                seq.append(f"{item['outcomes'][PAIRED[j]] * 100:.2f}" if item["n"] else "--")
        s.append(line(seq))
    label = "test" if split == "test" else "development"
    s.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{Joint success (\%) on the " + label + r" notes by exposure. Direct and Shuffle use the original "
            r"and shuffled priorities. Recall and Vanilla mask the query with paired and 128-step uniform practice. "
            r"The three word-count groups partition all episodes. The final rows overlap with them and each other.}"
            r"\label{tab:exposure}\end{table*}",
        ]
    )
    (PAPER / "novelty-counts.tex").write_text("\n".join(s) + "\n")


def tests():
    matrix = np.array([[1.0, -1.0, 0.1], [0.0, 0.0, 0.1], [1.0, -1.0, 0.1], [1.0, -1.0, 0.1]])
    y = product_range(matrix, list("aabb"), list("ccdd"))
    np.testing.assert_allclose(y[2], 0.1)
    np.testing.assert_allclose(y[0], -y[1, ::-1])
    assert y[0, 0] < 0.75 < y[0, 1]
    assert np.allclose(
        product_range(matrix, ["a"] * 4, ["b"] * 4), np.array([[0.75, 0.75], [-0.75, -0.75], [0.1, 0.1]])
    )
    print("Product reweighting verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("register", "test", "dev", "checks"))
    p.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    a = p.parse_args()
    if a.command == "checks":
        tests()
    else:
        obj = record()
        if a.command != "register":
            docs = [run(b, a.command, obj) for b in a.sizes]
            if a.sizes == list(SIZES):
                tex(docs, a.command)
