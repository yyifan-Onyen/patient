"""Describe whether absent rewards reflect unfinished or parseable sentences.

Read only audited training histories and development replays. No selection,
training, or inference. Keep both copies of a shared random prefix visible.
"""

import json
from itertools import product

from .analysis import write
from .assessment import TRIALS
from .filled import HERE
from .plots import PAPER, polyline
from .sample import OUT

SCHEDULES = ("paired", "shuffle", "uniform", "vanilla")
LABELS = ("Paired", "Shuffled", "Uniform", "Vanilla")


def unpack(path):
    return json.loads(path.read_bytes())


def extract(b, name, trial):
    tag = f"recall-{b}-{name}-{trial}"
    logs = unpack(OUT / "trajectories" / (tag + ".json"))
    check = unpack(HERE / "training" / (tag + ".json"))
    dev = unpack(HERE / "dev" / "main" / tag / f"{trial}.json")
    assert logs["name"] == tag == dev["name"]
    assert logs["trial"] == dev["trial"] == trial
    n = 128 if name == "vanilla" else 96
    assert len(logs["steps"]) == check["n"] == n
    assert sum(v for k, v in dev["counts"].items() if not k.endswith("_correct")) == 7680
    vals = []
    for i, (s, t) in enumerate(zip(logs["steps"], check["steps"], strict=True), 1):
        assert s["step"] == i and t["total"] == 256
        assert s["rawhit"] == t["reward"]
        assert s["cut"] == t.get("unfinished", 0)
        assert t["total"] == sum(t.get(k, 0) for k in ("word", "completed", "invalid", "unfinished"))
        assert 0 <= t.get("recovered", 0) <= t.get("completed", 0)
        assert t["reward"] + t.get("recovered", 0) <= 256
        assert s["mixed"] or s["gradient"] == 0
        vals.append({
            "step": i, "mixed": s["mixed"], "gradient": s["gradient"], "reward": t["reward"],
            "recovered": t.get("recovered", 0), "copied": t.get("completed", 0), "cut": s["cut"],
        })
    last = max((v["step"] for v in vals if v["gradient"] > 0), default=0)
    assert last == logs["stats"]["last_gradient"]
    sl = vals[last:]
    tail = {k: sum(x[k] for x in sl) for k in ("mixed", "reward", "cut", "recovered", "copied")}
    tail.update(n=256 * len(sl), last=last, active=sum(v["gradient"] > 0 for v in vals),
                dev_strict=dev["strict"]["joint"], dev_extended=dev["metrics"]["joint"],
                dev_copied=dev["counts"].get("completed", 0), dev_cut=dev["counts"].get("unfinished", 0))
    return {"name": tag, "steps": vals, "summary": tail}


def panel(data, x, title, mode):
    # Each observation at the middle of a four-update block.
    n = len(data["steps"])
    origin, h, w = 0.53, 1.84, 3.13
    end = x + w * n / 128
    series = []
    vals = data["steps"]
    for key in ("reward", mode):
        series.append([sum(v[key] for v in vals[j:j+4]) / 1024 for j in range(0, n, 4)])
    last = data["summary"]["last"]
    a = x + w * last / 128
    top = origin + h
    out = [r"\node[anchor=west,font=\sffamily\bfseries\footnotesize,inner sep=0pt] at "
           f"({x},2.695)" + "{" + title + "};",
           rf"\fill[ink!6] ({a},{origin}) rectangle ({end},{top});"]
    for value in (0, .5, 1):
        y = origin + value * h
        out.append(rf"\draw[ink!23,line width=.32pt] ({x},{y})--({end},{y});")
        if x < 1:
            out.append(r"\node[anchor=east,inner sep=2pt] at " + f"({x},{y})" + "{"
                       + str(round(100*value)) + r"\%};")
    for j in range(0, n+1, 32):
        out.append(r"\node[anchor=north,inner sep=2pt] at " + f"({x+w*j/128},{origin})" + "{" + str(j) + "};")
    out.append(rf"\draw[ink!65,line width=.48pt,dash pattern=on 1pt off 1.3pt] ({a},{origin})--({a},{top});")
    secondary = "teal!88!black" if mode == "recovered" else "ochre!88!black"
    for j in (1, 0):
        curve = polyline(series[j], x, origin, end-x, h, 1.)
        style = (r"ink,line width=.98pt,dash pattern=on 2.5pt off 1.4pt", secondary + ",line width=1.08pt")[j]
        out.append(r"\draw[" + style + "] plot coordinates {" + curve + "};")
    y = origin + h * .50
    label = "Correct fill" if mode == "recovered" else "Cut off"
    out.append(r"\node[anchor=west,font=\sffamily\bfseries\footnotesize,text=" + secondary
               + ",inner sep=0pt] at " + f"({a+.09},{y+.13})" + "{" + label + "};")
    out.append(r"\node[anchor=west,inner sep=0pt] at " + f"({a+.09},{y-.2})"
               + "{" + str(n-last) + " steps};")
    return out


def figure(results):
    out = [r"\begin{figure}[t]\centering",
           r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round,line join=round]"]
    out += panel(results[8, "vanilla", 27], .81, "Vanilla 27", "recovered")
    out += panel(results[8, "shuffle", 37], 4.68, "Shuffled 37", "cut")
    out += [r"\draw[ink,line width=.98pt,dash pattern=on 2.5pt off 1.4pt] (1.27,-.04)--(1.88,-.04);",
            r"\node[anchor=west,inner sep=0pt] at (1.98,-.04) {Rewarded replies};",
            r"\node[anchor=east,inner sep=0pt] at (7.35,-.04) {Training update};",
            r"\end{tikzpicture}",
            r"\caption{Two 8B runs with zero joint success. Solid lines count correctly filled sentences (left) "
            r"or unfinished replies (right). Dashes show the fraction rewarded. Shading starts after the last "
            r"nonzero gradient norm. Each point pools four updates.}",
            r"\label{fig:format}", r"\end{figure}"]
    return "\n".join(out) + "\n"


def table(rows):
    body = [r"\begin{table*}[t]\centering\small", r"\setlength{\tabcolsep}{2pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr*{2}{rrrrrr}@{}}\toprule",
            r"&&\multicolumn{6}{c}{Qwen3-4B}&\multicolumn{6}{c}{Qwen3-8B}\\",
            r"\cmidrule(lr){3-8}\cmidrule(l){9-14}",
            "Schedule & Seed" + r" & Last & Left & Hits & Cut & Fill & Gain"*2 + r"\\", r"\midrule"]
    for idx, (name, label) in enumerate(zip(SCHEDULES, LABELS, strict=True)):
        if idx:
            body.append(r"\addlinespace[.28em]")
        for trial in TRIALS:
            row = [label if trial == TRIALS[0] else "", str(trial)]
            for b in (4, 8):
                r = rows[b, name, trial]["summary"]
                row.extend(f"{r[k]:,}" for k in ("last", "n", "reward", "cut", "recovered"))
                row.append(f"{100*(r['dev_extended'] - r['dev_strict']):.2f}")
            body.append(" & ".join(row) + r"\\")
    body += [r"\bottomrule\end{tabular*}",
             r"\caption{All recall schedules. Last is the final update with a positive logged gradient norm. "
             r"Of the subsequent training replies (Left), we count rewarded outputs (Hits), unfinished outputs "
             r"(Cut) and correctly filled complete sentences (Fill). Gain is the change in joint development success "
             r"in percentage points when the parser also accepts complete sentences. Only vanilla runs for 128 steps. "
             r"Uniform has the same first 96 steps.}",
             r"\label{tab:tails}", r"\end{table*}"]
    return "\n".join(body) + "\n"


def run():
    rows = {k: extract(*k) for k in product((4, 8), SCHEDULES, TRIALS)}
    for b, trial in product((4, 8), TRIALS):
        assert rows[b, "uniform", trial]["steps"] == rows[b, "vanilla", trial]["steps"][:96]
    for row in rows.values():
        v = row["summary"]
        print(row["name"], v["last"], v["n"], v["reward"], v["cut"], v["recovered"], v["mixed"])
    write(OUT / "stopping" / "replay.json", {v["name"]: v for v in rows.values()})
    (PAPER/"format-audit.tex").write_text(figure(rows))
    (PAPER/"stopping.tex").write_text(table(rows))


if __name__ == "__main__":
    run()
