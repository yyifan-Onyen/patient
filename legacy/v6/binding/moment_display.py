"""Read the registered moment audit, export small diagnostics and typeset a vector figure."""

import math
from pathlib import Path
from statistics import median

from . import no_signal as rec
from .assessment import identity
from .freeze import hashof, load

PAPER = Path("docs/paper/binding")


def entries():
    plan = hashof(load(rec.PLAN))
    source = identity("binding/moment_audit.py")
    z = []
    for name in rec.runs():
        values = load(rec.STUDY / "measure" / (name + ".json"))
        assert values["plan"] == plan and values["script"] == source
        for r, (a, b) in zip(values["rows"], rec.intervals(name), strict=True):
            assert (r["run"], r["begin"], r["end"]) == (name, a, b)
            assert r["checked"] == rec.SAMPLE * rec.TENSORS
            assert (r["training"]["active"] == 0) == (r["training"]["mixed"] == 0)
            z.append(r)
    assert len(z) == len({(r["run"], r["begin"]) for r in z}) == 42
    return z


def summary(z):
    for active in (False, True):
        v = [r for r in z if bool(r["training"]["active"]) == active]
        n = len(v)
        print("Active", active, n, "intervals", sum(item["checked"] for item in v), "sampled entries")
        print(
            "All yes",
            sum(x["training"]["yes"] == 8192 for x in v),
            "yes",
            sum(x["training"]["yes"] for x in v),
            8192 * n,
        )
        print("Changed at least", min(r["scaled"]["changed"] for r in v), "modules")
        for field in ("above", "moved", "scaled", "first", "second", "cosine", "max_abs", "relative_error"):
            a = [x[field] if field != "scaled" else x["scaled"]["relative"] for x in v]
            print(field, *(format(value, ".8g") for value in (min(a), median(a), max(a))))
        for t in [32, 64, 96]:
            a = [item["scaled"]["relative"] * 100 for item in v if item["begin"] == t]
            if a:
                print("Step", t, len(a), min(a), median(a), max(a))


def figure(z):
    lines = [
        r"\begin{figure*}[t]\centering",
        r"\begin{tikzpicture}[x=.968cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]",
    ]

    def text(x, y, txt, opt=""):
        lines.append(rf"\node[anchor=west,inner sep=0pt{opt}] at ({x:.4f},{y:.4f})" + "{" + txt + "};")

    def segment(x, y, end, h, opt):
        lines.append(rf"\draw[{opt}] ({x:.3f},{y:.3f}) -- ({end:.3f},{h:.3f});")

    def distribute(values, h):
        used = []
        for x, n in sorted(values):
            for k in range(19):
                y = h + ((k + 1) // 2) * (-1 if k % 2 == 1 else 1) * 0.116
                if not any((x - p) ** 2 + (y - q) ** 2 < 0.114**2 for p, q in used):
                    break
            assert abs(y - h) < 0.78
            used.append((x, y))
            yield x, y, n

    def marker(x, y, n):
        if n:
            lines.append(rf"\fill[ochre!88!black] ({x:.4f},{y:.4f}) ++(-.056,-.056) rectangle ++(.112,.112);")
        else:
            lines.append(rf"\fill[teal] ({x:.4f},{y:.4f}) circle[radius=.055cm];")

    text(0, 5.1, "A   Change in the LoRA update", r",font=\sffamily\small\bfseries")
    text(8.55, 5.1, "B   Error of the zero-gradient forecast", r",font=\sffamily\small\bfseries")
    for x in (0, 8.55):
        segment(x, 4.78, x + 7.65, 4.78, "ink,thin")
    labels = [(32, 3.91), (64, 2.32), (96, 1.0)]
    for t, h in labels:
        text(0, h, f"{t}--{t + 32}")
        text(8.55, h, f"{t}--{t + 32}")
    for panel, origin, dmin, dmax in [(0, 1.57, -2, 2), (1, 10.12, -3, 2)]:

        def position(power, origin=origin, lo=dmin, hi=dmax):
            return origin + 5.77 * (power - lo) / (hi - lo)

        for p in range(dmin, dmax + 1):
            x = position(p)
            segment(x, 0.43, x, 4.63, "ink!16,thin")
            text(x, 0.16, f"{10**p:g}" + r"\%", ",anchor=center")
        segment(origin, 0.43, position(dmax), 0.43, "ink,thin")
        for t, h in labels:
            selected = [r for r in z if r["begin"] == t]
            values = []
            for r in selected:
                value = r["relative_error"] if panel else r["scaled"]["relative"]
                v = math.log10(value * 100)
                assert dmin <= v <= dmax
                values.append((position(v), r["training"]["active"]))
            for x, y, n in distribute(values, h):
                marker(x, y, n)

    marker(1.55, -0.37, 0)
    text(1.74, -0.37, "All 32 gradient norms zero")
    marker(8.86, -0.37, 1)
    text(9.06, -0.37, "At least one nonzero gradient")
    lines.extend(
        [
            r"\end{tikzpicture}",
            r"""\caption{How far do the adapters move when training signals disappear?
Each point represents a direct verification run between the two steps in its row.
Horizontal scales are logarithmic. Points move vertically to avoid overlap.
(A) Norm of the change in the effective update $2BA$, relative to its initial norm in the interval.
(B) Norm of forecast error relative to the displacement of factors $A,B$, on a fixed sample of coordinates.}
\label{fig:moment}\end{figure*}""",
        ]
    )
    (PAPER / "moment-figure.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    obs = entries()
    summary(obs)
    figure(obs)
