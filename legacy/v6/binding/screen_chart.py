"""Source-level selection contrasts and sensitivity to the decision rule."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import screen_result as result
from . import screen_study as study
from .assessment import identity
from .freeze import commit, hashof, load

PAPER = Path("docs/paper/binding")
KEYS = {
    "plain": "Word prefix",
    "complete": "With stop",
    "transposed": "Exchange",
    "pair-plain": "Pair only",
    "pair-complete": "Pair + stop",
}
DRAFTS = {"any": "All", "granite": "G", "q14": "Q", "both": "G+Q", "selected": "Used"}


def bound(part):
    """Sharp, reader-independent selection bounds for bounded episode outcomes."""
    eligible, shared, scope, _ = result.catalog(part)
    clusters = defaultdict(list)
    for group, x in eligible.items():
        m = len(x)
        n = sum(d["accepted"]["both"] for d in x)
        if n:
            source = shared[group][0]
            assert sum(d["used"] for d in x) == 1 and all(d["accepted"]["both"] for d in x if d["used"])
            clusters[source].append((m, n))
    assert sum(map(len, clusters.values())) == scope["both"]
    tests = {
        "both-any": lambda m, n: 1 - n / m,
        "selected-any": lambda m, n: 1 - 1 / m,
        "selected-both": lambda m, n: 1 - 1 / n,
    }
    limits = {k: mean(mean(f(m, n) for m, n in x) for x in clusters.values()) for k, f in tests.items()}
    return dict(caps=limits, count=len(clusters), scope=scope)


def collect(part):
    sig = study.locked()
    bounds = bound(part)
    docs = {}
    for b in (4, 8):
        path = study.ROOT / "estimates" / f"{part}-{b}.json"
        d = load(path)
        assert d["plan"] == sig and d["size"] == b and d["part"] == part
        assert d["scope"] == bounds["scope"]
        assert d["code"] == identity("binding/screen_result.py")
        for k, x in d["scores"].items():
            assert x["people"] == bounds["count"] and x["designs"] == d["scope"]["both"]
            s = x["scores"]
            assert s["plain"] <= s["pair-plain"] and s["complete"] <= s["pair-complete"]
            assert abs(s["transposed"] - s["plain"] - s["exo-gain"] + s["exo-regress"]) < 1e-12
            print(b, k, *(f"{100 * s[z]:.3f}" for z in KEYS), "changes", f"{100 * s['end-change']:.2f}")
        for name, limit in bounds["caps"].items():
            left, right = name.split("-")
            for key, r in d["contrast"][name].items():
                y = d["scores"][left]["scores"][key] - d["scores"][right]["scores"][key]
                assert r["n"] == bounds["count"] and abs(r["delta"] - y) < 1e-12
                assert abs(y) <= limit + 1e-12
        for name, i in d["reads"].items():
            assert i == identity(str(study.ROOT / part / str(b) / name))
        print(b, "device discrepancies", d["replay"], "without pass", d["no_pass"])
        docs[b] = d
    record = dict(inputs={str(k): hashof(v) for k, v in docs.items()}, **bounds)
    commit(study.ROOT / "estimates" / f"{part}-bounds.json", record)
    return docs, bounds


def render(docs, bounds, part):
    """Numeric comparison on the left and a zero-centered matched contrast on the right."""
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]

    def point(x, y):
        return f"({x:.4f},{y:.4f})"

    def rule(x, y, x2, y2, opts):
        lines.append(r"\draw[" + opts + "] " + point(x, y) + " -- " + point(x2, y2) + ";")

    def label(x, y, string, opts=""):
        lines.append(r"\node[inner sep=0pt," + opts + "] at " + point(x, y) + " {" + string + "};")

    bold = r"font=\sffamily\footnotesize\bfseries"
    small = r"font=\sffamily\scriptsize"
    ink = "draw=ink!65,line width=.48pt"
    rule(0, 1.22, 15.7, 1.22, ink)
    label(0.03, 0.88, "Frozen reader", "anchor=west," + bold)
    label(5.85, 0.88, "Success by filter (\\%)", bold)
    label(11.45, 0.88, "G+Q minus All (points)", "text=teal," + bold)
    label(15.7, 0.88, r"$\Delta$", "anchor=east," + bold)
    columns = [3.49, 4.62, 5.75, 6.94, 8.14]
    for x, name in zip(columns, DRAFTS.values(), strict=True):
        label(x, 0.38, name, small)
    center = 11.45
    estimands = [d["contrast"]["both-any"][k] for d in docs.values() for k in KEYS]
    extreme = max(abs(r[k]) for r in estimands for k in ("lo", "hi", "delta"))
    limit = max(1, math.ceil(extreme * 100))
    if limit > 5:
        limit = 2 * math.ceil(limit / 2)

    def xcoord(delta):
        return center + 2.63 * delta * 100 / limit

    for tick in (-limit, 0, limit):
        x = xcoord(tick / 100)
        label(x, 0.38, (f"${tick:+d}$") if tick else "0", small)
        rule(x, 0.13, x, -4.73, ink if not tick else "draw=ink!16,line width=.3pt")
    rule(0, 0.12, 15.7, 0.12, ink)
    for i, (b, d) in enumerate(docs.items()):
        y = -0.16 - i * 2.49
        label(0.04, y, str(b) + "B", "anchor=west," + bold)
        for j, (k, name) in enumerate(KEYS.items()):
            v = y - j * 0.45
            label(0.68, v, name, "anchor=west" + (",text=ink!82" if j > 2 else ""))
            for x, mode in zip(columns, DRAFTS, strict=True):
                score = d["scores"][mode]["scores"][k]
                label(x, v, f"{100 * score:.1f}", "text=teal," + bold if mode == "both" else "")
            rec = d["contrast"]["both-any"][k]
            ll, rr, t = (xcoord(rec[which]) for which in ("lo", "hi", "delta"))
            color = "teal" if j < 3 else "ink"
            rule(ll, v, rr, v, f"{color},line width=1pt")
            for xt in (ll, rr):
                rule(xt, v - 0.063, xt, v + 0.063, f"{color},line width=.66pt")
            if j < 3:
                lines.append(r"\fill[teal] " + point(t, v) + " circle[radius=.071];")
            else:
                lines.append(r"\draw[ink,fill=white,line width=.76pt] " + point(t, v) + " circle[radius=.066];")
            label(15.74, v, "$%+.2f$" % (100 * rec["delta"]), "anchor=east")
        rule(0, y - 2.11, 15.7, y - 2.11, ink if i else "draw=ink!36,line width=.38pt")
    title = "Test" if part == "test" else "Development"
    n = bounds["scope"]["both"]
    people = bounds["count"]
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"\caption{"
            + title
            + r" narratives. We compare drafts of the same "
            + str(n)
            + " designs on "
            + str(people)
            + " profiles. All averages over structurally eligible drafts. G and Q retain those read "
            r"correctly by Granite and Qwen3-14B respectively. G+Q requires both, and Used is the original draw "
            r"from their intersection. Filled points use the words in the account. Open points restrict the same "
            r"score to the two reference words after inference. The right panel reports paired changes with "
            r"pointwise 95\% bootstrap intervals over profiles.}",
            r"\label{fig:selection}\end{figure*}",
        ]
    )
    return "\n".join(lines) + "\n"


def details(docs, bounds, part):
    selected = bounds["scope"]["both"]
    n_all = bounds["scope"]["available"]
    assert n_all - selected == bounds["scope"]["without_pass"]
    outcome = [docs[b]["scores"]["any"]["scores"] for b in (4, 8)]

    def pct(key):
        return " and ".join(f"{100 * d[key]:.2f}\\%" for d in outcome)

    def diff(k):
        z = [docs[b]["contrast"]["both-any"][k]["delta"] for b in (4, 8)]
        return " and ".join("$%+.2f$" % (100 * v) for v in z)

    def misses(k):
        return " and ".join(str(docs[b]["replay"][k]) for b in (4, 8))

    scores = [
        r"\paragraph{All eligible drafts on " + ("development" if part == "dev" else "test") + ".}",
        "We reran both frozen readers on CPU, including every structurally eligible draft of every design "
        "with a retained account. We kept the question fixed. We averaged joint outcomes within design, "
        "then within profile, then over profiles. "
        f"Figure~\\ref{{fig:selection}} holds this set fixed. Of the {n_all} designs with a draft, "
        f"{n_all - selected} had none that both screeners could recover. "
        "The change from all drafts to the intersection was "
        + diff("plain")
        + " points for prefix scoring and "
        + diff("transposed")
        + " after exchange, for 4B and 8B respectively.",
        r"\paragraph{What can selection change?}",
        "If $n$ of $m$ drafts survive for a design, removing the others can move a mean in $[0,1]$ "
        "by at most $1-n/m$. This follows by writing the full mean as a mixture of the retained and rejected means. "
        "Averaging this bound with the same profile weights gives "
        f"{100 * bounds['caps']['both-any']:.2f} points here. "
        "This is a worst case over possible readers, conditional on a design having at least one accepted draft.",
        r"\paragraph{Word endings.}",
        "A candidate word can be a prefix of another reply. We also maximize the log probability of the word "
        "followed immediately by the end token. If the first word's probability including the stop exceeds "
        "the second prefix probability, no other candidate can win. Otherwise we search all competitive prefixes. "
        "On all drafts of the matched designs the short certificate applied to "
        + pct("end-certificate")
        + " of accounts, and requiring the stop changed "
        + pct("end-change")
        + " of predictions. "
        "On the original draws, the CPU and GPU prefix readers disagreed on "
        + misses("plain")
        + f" of {2 * selected:,} words, and their exchange decisions disagreed on "
        + misses("transposed")
        + ".",
    ]
    return "\n".join(scores) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test", "check"))
    a = p.parse_args()
    if a.part == "check":
        for part in ("dev", "test"):
            print(part, study.locked(), bound(part))
        return
    docs, bounds = collect(a.part)
    (PAPER / "selection-figure.tex").write_text(render(docs, bounds, a.part))
    (PAPER / "selection-result.tex").write_text(details(docs, bounds, a.part))


if __name__ == "__main__":
    main()
