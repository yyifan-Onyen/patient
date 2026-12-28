"""Tabulate all registered field orders and validate the underlying profiles."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from . import diagnostics, freeze
from . import field_eval as ev
from . import field_register as gate
from . import field_score as sc
from . import field_task as task

PAPER = Path("docs/paper/binding")
COLUMNS = ("joint", "fact_joint", "tag_joint", "correct", "assent", "invalid", "inconsistent")
DISPLAY = [
    ("frozen", "verdict"),
    ("frozen", "fact"),
    ("verdict", "verdict"),
    ("fact", "fact"),
    ("verdict", "fact"),
    ("fact", "verdict"),
]


def verify(part):
    data = freeze.load(task.ROOT / "reports" / f"{part}.json")
    assert data["scope"] == (gate.check() if part == "dev" else gate.pin())
    for b in gate.SIZES:
        for job in ev.jobs(b, part):
            _, _, kind, t, fit, order = job
            record = data["runs"][str(b)][kind][fit + "-" + order][str(t)]
            assert record["receipt"] == ev.verify(job, data["scope"])
        for kind in ev.conditions(part):
            raw = data["runs"][str(b)][kind]
            keys = {k: {int(t): v for t, v in vals.items()} for k, vals in raw.items()}
            rebuilt = sc.combine(keys)
            saved = data["tables"][str(b)][kind]
            check = saved["matched"].copy()
            check.pop("holm", None)
            assert saved | dict(matched=check) == rebuilt
    tests = [data["tables"][str(b)]["main"]["matched"] for b in gate.SIZES]
    assert [x["holm"] for x in tests] == diagnostics.holm([x["p"] for x in tests])
    return data


def export(data):
    arms = []
    for b in gate.SIZES:
        for kind, cases in data["runs"][str(b)].items():
            for key, items in cases.items():
                fit, order = key.split("-")
                for t, record in items.items():
                    steps = data["training"].get(task.name(b, fit, int(t))) if fit != "frozen" else None
                    assert (steps is None) == (fit == "frozen")
                    stats = record["average"]
                    assert stats["joint"] <= min(stats["fact_joint"], stats["tag_joint"])
                    source = record["by_source"]
                    assert all(math.isclose(stats[k], mean(r[k] for r in source.values())) for k in stats)
                    cost = record["resources"]
                    base = dict(
                        size=b, condition=kind, learner=fit, instruction=order, trial=int(t), profiles=len(source)
                    )
                    resource = {
                        k: steps[k] if steps else None for k in ("seconds", "peak", "last_grad", "last_positive")
                    }
                    detail = {
                        k: steps["counts"][k] if steps else None
                        for k in (
                            "correct_mixed",
                            "correct_groups",
                            "correct_rewards",
                            "confirm_mixed",
                            "confirm_groups",
                            "confirm_rewards",
                            "prompt",
                            "answer",
                            "clipped",
                        )
                    }
                    arms.append(base | stats | {"eval_" + k: v for k, v in cost.items()} | resource | detail)
    path = task.ROOT / "reports" / (data["part"] + ".csv")
    with path.open("w") as f:
        writer = csv.DictWriter(f, list(arms[0]))
        writer.writeheader()
        writer.writerows(arms)
    print(path.name, len(arms), freeze.hashof(arms))


def row(*args):
    return " & ".join(map(str, args)) + r"\\"


def mathmode(value):
    return "$" + value + "$"


def layout(tables, part):
    extra = part == "test"
    fields = list(COLUMNS) + (["shift"] if extra else [])
    head = ["Joint", "Fact", "Verdict", "Correct", "Assent", "Invalid", "Conflict"] + (["Reword"] if extra else [])
    desc = "Test" if extra else "Development"
    out = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lll" + "r" * len(fields) + r"@{}}\toprule",
        row("Model", "Train", "Reply", *head),
    ]
    foot = []
    for b in gate.SIZES:
        out.append(r"\midrule")
        main = tables[str(b)]["main"]
        for j, (learner, request) in enumerate(DISPLAY):
            key = learner + "-" + request
            avg = main["average"][key]
            if extra:
                avg = avg | dict(shift=tables[str(b)]["paraphrase"]["average"][key]["joint"])
            if j in (2, 4):
                out.append(r"\addlinespace[2pt]")
            out.append(
                row(
                    f"{b}B" if j == 0 else "",
                    learner.title(),
                    request.title(),
                    *(f"{100 * avg[c]:.1f}" for c in fields),
                )
            )
        test = main["matched"]
        diff = "/".join(f"{x * 100:+.1f}" for x in test["trials"])
        ci = [f"{100 * test[key]:+.1f}" for key in ("delta", "lo", "hi")]
        p = r"<.001" if test["holm"] < 0.001 else f"={test['holm']:.3f}"
        foot.append(row(f"{b}B", mathmode(diff), mathmode(ci[0]), mathmode(f"[{ci[1]}, {ci[2]}]"), mathmode("p" + p)))
    out.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\vspace{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
            row("Model", "Matched order, three seeds", "Difference", r"95\% interval", "Holm"),
            r"\midrule",
            *foot,
            r"\bottomrule\end{tabular*}",
            r"\caption{" + desc + r" results (\%) for the field requested first in training and at evaluation. "
            r"Joint requires both fields on all four inputs. Fact and Verdict each require one field on all four. "
            r"Correct and Assent count specific corrections and explicit agreement among false statements. "
            r"Invalid counts malformed or unfinished replies. Conflict counts well-formed combinations "
            r"whose verdict contradicts their own answer. Both use all replies as denominator. "
            + (r"Reword gives joint success after rewording. " if extra else "")
            + r"Below, matched fact-first minus matched verdict-first on the original accounts, in points. "
            r"Intervals resample whole profiles. The two sign-flip tests use the Holm adjustment.}",
            r"\label{tab:two-fields-" + part + r"}\end{table*}",
        ]
    )
    return "\n".join(out) + "\n"


def trial():
    """In-memory layout check. Cannot write a table."""
    import random

    rng = random.Random(94)
    for part in ("dev", "test"):
        tables = {}
        for b in gate.SIZES:
            configs = {}
            for condition in ev.conditions(part):
                average = {"-".join(k): {m: rng.random() for m in COLUMNS} for k in DISPLAY}
                configs[condition] = dict(
                    average=average, matched=dict(delta=0.0, lo=-1.0, hi=1.0, holm=1.0, trials=[-1.0, 0.0, 1.0])
                )
            tables[str(b)] = configs
        tex = layout(tables, part)
        assert tex.count(r"\begin{tabular*}") == tex.count(r"\end{tabular*}") == 2
        assert len([r for r in tex.splitlines() if r.count(" & ") == 9 + int(part == "test")]) == 13
        print(part, "layout checked", len(tex))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test", "check"))
    mode = p.parse_args().part
    if mode == "check":
        trial()
    else:
        data = verify(mode)
        export(data)
        (PAPER / f"two-fields-{mode}.tex").write_text(layout(data["tables"], mode))
