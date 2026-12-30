"""Bind the post hoc conditional-fallback table to all eight input receipts."""

from pathlib import Path

import numpy as np

from . import repair_fixed as r
from .assessment import identity
from .freeze import commit, hashof, load

PAPER = Path("docs/paper/binding")
SPLITS = dict(main="Notes", paraphrase="Reworded", prose="Prose", dialogue="Dialogue")


def group(size, cond, digest):
    file = r.ROOT / f"{size}-{cond}.json"
    obs = load(file)
    keys = obs["identity"]
    original = r.src.ROOT / "test" / str(size) / f"{cond}-3.json"
    assert keys["match"] == identity(r.exact.__file__) and keys["script"] == identity(r.__file__)
    assert keys["plan"] == digest and keys["source"] == identity(str(original))
    assert obs["size"] == size and obs["condition"] == cond and obs["denom"] == 3 * 8**4 * obs["episodes"]
    return obs, load(original), hashof(obs)


def band(values):
    return "$[{:+.2f}, {:+.2f}]$".format(*(100 * x for x in values))


def render():
    digest = r.src.verify()
    lines = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}\toprule",
        r"& &\multicolumn{2}{c}{Backup alone}&\multicolumn{3}{c}{Fixed quality, all three runs}"
        r"&\multicolumn{2}{c}{Omit any one run}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
        r"Size & Input & Hits & Pairs & Hits only & Pairs only & Observed & Strict & Exchange\\\midrule",
    ]
    sources = {}
    facts = {}
    for b in (4, 8):
        for j, (c, name) in enumerate(SPLITS.items()):
            file, old, sha = group(b, c, digest)
            sources[f"{b}/{c}"] = sha
            counts = file["masks"]["transposed"]
            x = file["methods"]["paired-shuffle"]
            r0 = x["transposed"]
            n = file["episodes"]
            assert counts["episodes"] == n
            show = [f"{b}B" if not j else "", name, str(counts["hit"]), str(counts["joint"])]
            assert r0["bound"]["joint"] == r0["bound"]["either"]
            for z in ("hits", "joint"):
                show.append(band(np.asarray(r0["bound"][z]) / file["denom"]))
            show.append(f"${100 * r0['average']:+.2f}$")
            for z in ("strict", "transposed"):
                arr = x[z]["without"]
                assert np.allclose(arr, [(sum(x[z]["seeds"]) - v) / 2 for v in x[z]["seeds"]])
                show.append(band((min(arr), max(arr))))
            lines.append(" & ".join(show) + r"\\")
            if c == "main" and b == 8:
                strict = x["strict"]["average"]
                loss = counts["joint"] / (3 * n)
                assert counts["joint"] == 543 and counts["hit"] == 1128
                assert old["methods"]["shuffle-37"]["strict"]["invalid"] == 1
                assert old["methods"]["vanilla-27"]["strict"]["invalid"] == 1
                d = np.array(r0["bound"]["joint"]) / file["denom"]
                assert abs(d[0] - (strict - loss)) < 1.0e-12
                assert 0.0 < (d[1] - d[0]) < 0.00006
                assert round(x["strict"]["without"][1] * 100, 2) == 0.07
                assert round(x["transposed"]["without"][1] * 100, 2) == 0.08
                paired = file["methods"]["paired-vanilla"]
                assert round(paired["strict"]["without"][0] * 100, 2) == -0.98
                facts = dict(gap=strict, removal=loss, lo=d[0], hi=d[1])
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule\end{tabular*}"
    lines.extend(
        [
            r"\caption{Test differences in points between linked and shuffled recall. The frozen exchange "
            r"reader alone recovers the indicated numbers of histories (Hits) and whole episodes (Pairs). "
            r"We compare bounds matching either count with the actual difference after exchange. "
            r"Matching both counts gives exactly the Pairs only bounds in every row. "
            r"At right we instead keep the actual scoring rule and omit each paired trial in turn. "
            r"Strict gives invalid answers no credit. Exchange dispatches them to the frozen reader. "
            r"The ranges describe the recorded sample.}",
            r"\label{tab:fixed-backup}\end{table*}",
        ]
    )
    path = PAPER / "quality-values.tex"
    path.write_text("\n".join(lines) + "\n")
    result = dict(sources=sources, code=identity(__file__), article=identity(str(path)), facts=facts)
    commit(r.ROOT / f"report-{identity(__file__)[:12]}.json", result)
    print("exact", facts, result["article"])


if __name__ == "__main__":
    render()
