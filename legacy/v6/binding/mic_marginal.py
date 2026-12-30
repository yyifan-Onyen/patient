"""Cross-tabulate the best available word and completely sampled strings.

Only replays the one-word verification rule. Exact takes a literal
statement with one inserted word as an additional diagnostic.
"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import mic_choice as q
from .assessment import identity
from .filled import project
from .freeze import commit, hashof, load
from .protect_report import sample_inputs
from .results import turn_score

ROOT = q.ROOT
PAPER = Path("docs/paper/binding")


def replay(b, m):
    raw = sample_inputs(q.original(b, m), q.SPLIT, q.trial(b, m), 3840)
    ids, _, _ = q.experiment()
    samples = [raw[i * q.K + k] for i in ids for k in range(q.K)]
    obs = load(q.tr.filename(b, q.SPLIT, m, "main"))
    assert obs["tag"]["weights"] == q.design()["settings"][m]["model"]
    forecasts = [obs["rows"][i // 2] for i in ids[::2]]
    return score(samples, forecasts)


def compare(b, m, plan):
    z = load(q.file(m, "samples"))
    ids, _, _ = q.experiment()
    assert z["plan"] == plan and z["reader"] == m
    assert z["seeds"] == hashof(q.request(ids, q.trial(b, m)))
    pairs = q.top(m)
    samples = [(v["text"], v["finish"]) for v in z["draws"]]
    return score(samples, pairs), hashof([z, pairs])


def joint(x):
    return float(np.prod(np.asarray(x).reshape(-1, 4, q.K).mean(axis=2), axis=1).mean())


def score(samples, forecasts):
    rows, docs, _ = q.mic.make(q.SPLIT, q.CASE)
    n = len(rows)
    assert len(forecasts) == n // 2 == 480 and len(samples) == q.K * n
    kind = Counter()
    grouped = Counter()
    exact = []
    strict = []
    matches = []
    target = q.TARGET
    first = [r["plain"] for r in forecasts]
    largest = Counter(first).most_common(1)[0]
    blocked = [
        (a if a != target else b) if row["plain"] == target else row["plain"]
        for row in forecasts
        for a, b in [row["words"]]
    ]
    assert all(v != target for v in blocked)
    truth = [r["target"] for r in rows[::2]]
    assert target not in truth
    correct = np.array(first) == truth
    alt = np.array(blocked) == truth
    assert np.all(correct <= alt)
    by_history = 0
    for i, ((text, finish), j) in enumerate(zip(samples, np.repeat(np.arange(n), q.K), strict=True)):
        word, status = project(text, finish, docs[j].query)
        r = rows[j]
        single = word if status == "word" else ""
        kind[status] += 1
        y = turn_score(text, finish, r, "recall")[0]["hit"]
        assert y == int(single == r["target"])
        strict.append(y)
        exact.append(int(word == r["target"]))
        matches.append(int(first[j // 2] == single))
        if first[j // 2] == target:
            grouped["denom"] += 1
            grouped[status] += 1
            grouped["to"] += int(single == target)
            grouped["complete_gt"] += int(status == "completed" and word == r["target"])
        if i % (2 * q.K) == 2 * q.K - 1:
            by_history += int(any(matches[-2 * q.K :]))
    assert grouped["denom"] == first.count(target) * q.K * 2
    assert sum(kind.values()) == n * q.K
    assert all(a <= b for a, b in zip(strict, exact, strict=True))
    return dict(
        n=n * q.K,
        correct=int(correct.sum()),
        rank_to=first.count(target),
        mode=largest,
        blocked_correct=int(alt.sum()),
        rank_solved=int(correct.reshape(-1, 2).all(1).sum()),
        alternative_solved=int(alt.reshape(-1, 2).all(1).sum()),
        exact=joint(exact),
        strict=joint(strict),
        successful=sum(strict),
        identified=sum(exact),
        equal=sum(matches),
        any_match=by_history,
        grouped={k: grouped[k] for k in ("denom", "word", "completed", "invalid", "unfinished", "to", "complete_gt")},
        format={k: kind[k] for k in ("word", "completed", "invalid", "unfinished")},
    )


def display(r):
    lines = [
        r"\begin{table*}[t]\small\centering\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}\toprule",
        r"Size & Run & \multicolumn{3}{c}{Before the rehearsal} & \multicolumn{7}{c}{After the rehearsal}\\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-12}",
        r" & & Rank & Word & Joint & Rank & Word & Joint & Filled & \textit{to} & Said it & Any match\\\midrule",
    ]
    mapping = dict(vanilla="Vanilla", shuffle="Shuffled", paired="Linked")
    for b in q.tr.SIZES:
        for j, m in enumerate(q.tr.methods(b)):
            base = r[m]["original"]
            after = r[m]["added"]
            fields = [
                f"{b}B" if j == 0 else "",
                "Frozen" if j == 0 else mapping[m.split("-")[2]] + " " + str(q.trial(b, m)),
            ]
            for d in (base, after):
                fields.extend(
                    [str(d["rank_solved"]), f"{100 * d['format']['word'] / d['n']:.1f}", f"{100 * d['strict']:.1f}"]
                )
            fields.extend(
                [
                    f"{100 * after['exact']:.1f}",
                    str(after["rank_to"]),
                    str(after["grouped"]["to"]) if after["rank_to"] else "---",
                    str(after["any_match"]),
                ]
            )
            lines.append(" & ".join(fields) + r"\\")
        if b == 4:
            lines.append(r"\addlinespace[3pt]")
    lines.extend(
        [
            r"""\bottomrule\end{tabular*}
\caption{Post hoc comparison with the added sentence that repeats neither answer.
Rank counts solved episodes out of 240 using a word ranking. Word is the percentage of 7,680 draws returning
a single word. Joint and Filled give sampled joint success in percent under strict and literal completion scoring.
The last columns count histories with \emph{to} ranked first out of 480, complete single-word responses matching
that prediction among 16 draws per such history, and histories where at least one of the 16 draws matches the
ranked word, whatever it was. Frozen uses the first trial.}
\label{tab:micformat}\end{table*}"""
        ]
    )
    (PAPER / "mic-forms.tex").write_text("\n".join(lines) + "\n")


def run(complete):
    key = q.verify()
    r = {}
    for b in q.tr.SIZES:
        for m in q.tr.methods(b):
            orig = replay(b, m)
            rec = dict(original=orig)
            if complete:
                data, stamp = compare(b, m, key)
                rec.update(added=data, bill=stamp)
                if m == "recall-8-vanilla-27":
                    assert data["rank_to"] == 385
                print(m, data["rank_to"], data["grouped"]["to"], data["rank_solved"], data["strict"], flush=True)
            else:
                print(m, orig["rank_solved"], orig["format"], orig["strict"], flush=True)
            r[m] = rec
    if complete:
        assert len(r) == 20
        commit(ROOT / "overview.json", dict(plan=key, results=r, calculation=identity(__file__)))
        display(r)
    print(hashof(r))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("scope", choices=("check", "results"))
    a = p.parse_args()
    run(a.scope == "results")
