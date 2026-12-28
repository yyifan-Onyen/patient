"""Separate alternative identification, binding to a slot and paired scoring."""

import argparse
import itertools
from collections import defaultdict
from statistics import mean

from . import realign as study
from .analysis import write
from .diagnostics import infer
from .freeze import commit, load
from .grid import experiment
from .results import material, turn_score

P = study.parent
ORDERS = ("plain", "transposed")


def summaries(rows, texts, entries, words):
    assert len(entries) == len(texts) == len(words) == len(rows) == 4
    x, y = rows[0]["choices"]
    assert {x, y} == {r["target"] for r in rows}
    flags = []
    for r, h, w in zip(rows, texts, words, strict=True):
        assert w == r["claim"]
        match = study.alt.propose(h, w)
        flags.append(
            dict(
                reciprocal=match.mutual,
                recovered=set(match.pair) == {x, y},
                enabled=match.mutual and set(match.pair) == {x, y},
            )
        )
    data = {"source": rows[0]["source"], "group": rows[0]["group"]}
    for k in flags[0]:
        data[k] = mean(int(v[k]) for v in flags)
        data[k + "_all"] = int(all(v[k] for v in flags))
    for style in study.POLICIES:
        a, b, c, d = [z[style] for z in entries]
        pair = a["words"]
        if style != "statement":
            assert a == b and c == d
        if style == "statement" and data["enabled_all"]:
            assert a == b and c == d
        captured = a == b and c == d and set(pair) == set(c["words"]) == {x, y}
        replay = captured and texts[0].swap(x, y) == texts[2] and texts[2].swap(x, y) == texts[0]
        exact = replay and a["observed"] == c["intervention"] and a["intervention"] == c["observed"]
        data[style + "_pair"] = int(captured)
        data[style + "_reversible"] = int(replay)
        data[style + "_matched"] = int(exact)
        for option in ORDERS:
            label = style + "_" + option + "_"
            out = [r[option] for r in (a, b, c, d)]
            q = [turn_score(z, "stop", r, "recall")[0] for r, z in zip(rows, out, strict=True)]
            stats = {
                k: mean(z[k] for z in q if k in z)
                for k in ("hit", "corrected", "confirmed", "agreed_in_error", "misreject", "outside")
            }
            stats["joint"] = int(all(z["hit"] for z in q))
            stats["same_answer"] = int(out[0] == out[1] and out[2] == out[3])
            stats["coherent"] = int(stats["same_answer"] and {out[0], out[2]} == {x, y})
            if exact and option == "transposed":
                assert stats["joint"] == stats["hit"] and stats["coherent"]
                assert stats["joint"] >= data[style + "_plain_joint"]
            data.update({label + k: v for k, v in stats.items()})
    return data


def score(part, b, m, c):
    data, new, selectors, docs, words = study.verify(part, b, m, c)
    items = [
        {k: (data["rows"][i // 2] if z == -1 else new["rows"][z]) for k, z in q.items()}
        for i, q in enumerate(selectors)
    ]
    rows = material(part, c)
    groups = []
    for i in range(0, len(rows), 4):
        s = slice(i, i + 4)
        groups.append(summaries(rows[s], docs[s], items[s], words[s]))
    assert all(z["statement_reversible"] == 1 for z in groups if z["enabled_all"])
    keys = [k for k in groups[0] if k not in ("source", "group")]
    summary = {k: mean(g[k] for g in groups) for k in keys}
    return dict(method=m, groups=groups, summary=summary, extra=new["cost"], base=data["seconds"])


def aggregate(d):
    by = defaultdict(list)
    for r in d:
        for z in r["groups"]:
            by[z["source"]].append(z)
    means = {k: {s: mean(row[k] for row in v) for s, v in sorted(by.items())} for k in d[0]["summary"]}
    scores = {k: mean(v.values()) for k, v in means.items()}
    contrasts = {}
    for a, b in [
        ("own_transposed", "default_transposed"),
        ("statement_transposed", "own_transposed"),
        ("statement_transposed", "default_transposed"),
        ("statement_transposed", "statement_plain"),
        ("statement_plain", "default_plain"),
        ("own_transposed", "own_plain"),
    ]:
        for metric in ("joint", "hit", "outside", "misreject"):
            x, y = means[a + "_" + metric], means[b + "_" + metric]
            delta = infer([v - y[k] for k, v in x.items()])
            delta["seeds"] = [r["summary"][a + "_" + metric] - r["summary"][b + "_" + metric] for r in d]
            contrasts[a + "-" + b + "-" + metric] = delta
    return dict(scores=scores, contrasts=contrasts, records=d)


def show(part, b, kind, c, rows):
    d = aggregate(rows)
    s = d["scores"]
    print(
        part,
        b,
        kind,
        c,
        len(rows),
        "covered",
        round(100 * s["enabled_all"], 2),
        "joint/hit",
        *(
            f"{100 * s[w + '_' + u + '_joint']:.1f}/{100 * s[w + '_' + u + '_hit']:.1f}"
            for w, u in itertools.product(study.POLICIES, ORDERS)
        ),
        flush=True,
    )
    return d


def report(part, b):
    assert load(study.ROOT / "plan.json") == study.definition()
    if part == "test":
        P.finish(b)
    for c in study.CONDITIONS:
        table = {}
        for arm in ["frozen/recall", *P.ARM]:
            names = [experiment(b, arm, t).name for t in study.TRIALS]
            if arm == "frozen/recall":
                names = names[:1]
            if part == "dev":
                names = [m for m in names if study.path(part, b, m, c).exists()]
            if not names:
                continue
            table[arm] = show(part, b, arm, c, [score(part, b, m, c) for m in names])
        f = study.ROOT / "report" / part / str(b) / (c + ".json")
        if part == "test":
            assert len(table) == 4
            commit(f, table)
        elif table:
            write(f, table)


def evidence():
    for c in study.CONDITIONS:
        rows = material("dev", c)
        docs, words = study.records("dev", c)
        for h, x in zip(docs, words, strict=True):
            r = study.alt.propose(h, x)
            if r.mutual:
                a, b = r.pair
                assert study.alt.propose(h, a) == study.alt.propose(h, b) == r
        for b in study.SIZES:
            m = f"frozen-{b}"
            data, texts, words = study.book("dev", b, m, c)
            req, selectors = study.requests(data, texts, words)
            print(c, b, len(rows), len(req), len(selectors))
            assert all(z["default"] == -1 for z in selectors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["check", "dev", "test"])
    p.add_argument("b", nargs="*", type=int)
    opt = p.parse_args()
    if opt.part == "check":
        evidence()
    else:
        for b in opt.b or study.SIZES:
            report(opt.part, b)
