"""Exploratory contrasts after examining the table of deterministic readers.

The family includes the best 4B reader seen on test prose. Resampling
accounts for sampling the same profiles at both sizes, conditional on
fits, filters and this display. No post-selection inference is claimed.
"""
from pathlib import Path

import numpy as np

from .assessment import identity
from .freeze import commit, load
from .pair_mass_study import ROOT, SIZES, TARGET, TRIALS, check, cost_summary, transpose

PAPER = Path("docs/paper/binding")
COMPS = {
    "route/frozen": "Base",
    "route/trained": "Fit",
    "route/direct": "One",
    "route/combined": "Align",
    "route/normalized": "Norm",
    "route/mix-shuffled": "Mix, shuffled",
    "mix-vanilla": "Mix, vanilla",
    "normalized-vanilla": "Norm, vanilla",
}


def paired(b, part, stamp):
    path = ROOT / "test" / f"{b}-{part}.json"
    d = load(path)
    assert d["plan"] == stamp and d["trials"] == list(TRIALS)
    rows, docs = transpose.inputs("test", part)
    assert d["profiles"] == [x["source"] for x in rows[::4]]
    assert d["n"] * 2 == len(docs) and cost_summary(d)[0] == 0
    for k in (TARGET, *COMPS):
        choices = d["raw"][k]
        assert len(choices) == len(TRIALS)
        assert d["scores"][k]["per_seed"] == [sum(y["joint"]) for y in choices]
        assert abs(np.mean([y["joint"] for y in choices])-d["scores"][k]["joint"]) < 1e-12
        assert all(len(y["joint"]) == d["n"] and set(y["joint"]) <= {0, 1} for y in choices)
    return d, identity(str(path))


def family():
    """Paired source resampling of all 16 contrasts. Preserve episode weights."""
    stamp = check()
    obs = []
    info, raw = {}, {}
    for b in SIZES:
        d, src = paired(b, "prose", stamp)
        chat, src_chat = paired(b, "dialogue", stamp)
        info[str(b)] = dict(prose=src, dialogue=src_chat, dialogue_solved=chat["scores"][TARGET]["per_seed"],
                            solved=d["scores"][TARGET]["per_seed"], saving=cost_summary(d)[2])
        if b == SIZES[0]:
            profiles = d["profiles"]
        assert profiles == d["profiles"]
        x = np.array([y["joint"] for y in d["raw"][TARGET]], dtype=np.int8)
        for k in COMPS:
            y = np.array([z["joint"] for z in d["raw"][k]], dtype=np.int8)
            z = x-y
            if k in d["contrasts"]:
                r = d["contrasts"][k]
                assert abs(z.mean()-r["delta"]) < 1e-12 and r["n"] == len(profiles)
                assert (r["fixed"], r["spoiled"]) == ((z > 0).sum(), (z < 0).sum())
            obs.append(z.mean(axis=0))
            raw[f"{b}/{k}"] = dict(change=z.mean(), gains=int((z > 0).sum()),
                                   losses=int((z < 0).sum()), trials=z.mean(axis=1).tolist())
    unique, ids, sizes = np.unique(profiles, return_inverse=True, return_counts=True)
    x = np.array(obs).T
    totals = np.zeros((len(unique), x.shape[1]))
    np.add.at(totals, ids, x)
    assert np.isclose(totals.sum(axis=0)/sizes.sum(), x.mean(axis=0)).all()
    assert len(unique) == 240 and len(profiles) == 954 and len(raw) == 16
    rng = np.random.default_rng(311027)
    mult = rng.multinomial(len(unique), np.repeat(1/len(unique), len(unique)), size=20000)
    z = (mult @ totals) / (mult @ sizes)[:, None]
    mu = x.mean(axis=0)
    se = z.std(axis=0, ddof=1)
    assert (se > 0).all()
    q = float(np.quantile(np.abs((z-mu)/se).max(axis=1), .95, method="higher"))
    for i, (k, r) in enumerate(raw.items()):
        r.update(lo=mu[i]-q*se[i], hi=mu[i]+q*se[i], se=se[i])
        print(k, *(round(100*r[name], 3) for name in ("change", "lo", "hi")), r["gains"], r["losses"])
    out = dict(reads=info, plan=stamp, code=identity("binding/pair_mass_chart.py"),
               n=len(unique), q=q, values=raw)
    return out


def chart(data):
    out = [r"\begin{figure*}[t]\centering",
           r"\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,text=ink,font=\sffamily\footnotesize]"]

    def rule(x, y, u, v, opts):
        out.append(r"\draw[" + opts + f"] ({x:.4f},{y:.4f}) -- ({u:.4f},{v:.4f});")

    def label(x, y, s, opts=""):
        out.append(r"\node[inner sep=0pt," + opts + f"] at ({x:.4f},{y:.4f}) " + "{" + s + "};")

    strong = r"font=\sffamily\footnotesize\bfseries"
    small = r"font=\sffamily\scriptsize"
    rule(0, 1.48, 15.72, 1.48, "ink!70,line width=.55pt")
    label(.03, 1.12, "Mix versus", "anchor=west," + strong)
    label(.03, .51, "prose", "anchor=west," + small)
    for i, k in enumerate(COMPS):
        y = -.50*i - (.16 if i >= 5 else 0)
        label(.03, y, COMPS[k], "anchor=west")
    rule(0, -2.33, 15.72, -2.33, "ink!20,line width=.4pt")
    rule(0, -4.02, 15.72, -4.02, "ink!70,line width=.55pt")
    for j, b in enumerate(SIZES):
        col = ("teal", "ochre")[j]
        left = 2.6 + j*6.74
        right = left + 6.35

        def pos(d, origin=left):
            return origin+(d+4)*4.22/16

        label(left, 1.12, f"{b}B", "anchor=west,text="+col+","+strong)
        label((left+pos(12))/2+.31, 1.12, "Change (points)", strong)
        label(right, 1.12, "Won / lost", "anchor=east," + strong)
        for a in (-4, 0, 4, 8, 12):
            label(pos(a), .51, "$" + str(a) + "$", small)
            rule(pos(a), .27, pos(a), -3.91, "ink!54,line width=.42pt" if a == 0 else "ink!14,line width=.32pt")
        for i, k in enumerate(COMPS):
            r = data["values"][f"{b}/{k}"]
            lo, mid, hi = (r[v]*100 for v in ("lo", "change", "hi"))
            assert -4 <= lo <= mid <= hi <= 12, (lo, mid, hi)
            y = -.50*i - (.16 if i >= 5 else 0)
            rule(pos(lo), y, pos(hi), y, col+",line width=.87pt")
            for a in (lo, hi):
                rule(pos(a), y-.054, pos(a), y+.054, col+",line width=.62pt")
            out.append(r"\filldraw[fill="+col+",draw=white,line width=.48pt] "
                       + f"({pos(mid):.4f},{y:.4f}) circle (2.1pt);")
            label(right, y, str(r["gains"]) + r"\,/\, " + str(r["losses"]), "anchor=east")
    out.extend([r"\end{tikzpicture}",
                r"\caption{Does weighting an exchange by its raw probability help? "
                "Each point compares Mix with another reader on the same 954 test prose episodes. "
                "Positive differences favor Mix. Counts are episodes won and lost over three matched runs "
                "(2,862 comparisons per row). Bars are simultaneous 95\\% bootstrap bands across these 16 "
                "exploratory comparisons. The first five rows use the base reader, the paired reader, "
                "or both. The last three change the training of the second reader.}",
                r"\label{fig:mass-comparisons}\end{figure*}"])
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    result = family()
    image = chart(result)
    commit(ROOT / "test" / "exchange-comparisons-v2.json", result)
    (PAPER / "mass-comparisons.tex").write_text(image)
    print("Standardized maximum, critical value", result["q"])
