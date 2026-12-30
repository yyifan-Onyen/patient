"""Render the fixed map, original contrasts and explicitly separate exploratory replays."""

import argparse
from pathlib import Path

import numpy as np

from . import qk_effect as paired
from . import qk_replay as extra
from .assessment import identity
from .freeze import hashof, load

q = paired.q
NAMES = dict(main="Original", paraphrase="Reworded", dialogue="Dialogue", prose="Prose")
TEX = Path("docs/paper/binding")
EXP = Path("docs/experiment/binding")


def verify(part):
    a, z = load(paired.ROOT / f"{part}.json"), load(extra.ROOT / f"{part}.json")
    assert a["plan"] == z["plan"] == q.check()
    assert a["versions"] == identity(paired.__file__) and z["code"] == identity(extra.__file__)
    assert a["split"] == part and len(a["effects"]) == 16 and len(z["effects"]) == 48
    for b in q.SIZES:
        for c in q.ORDER:
            tag = f"{b}/{c}"
            r, x = a["estimates"][tag], z["cells"][tag]
            assert a["files"][tag]["result"] == identity(str(q.output(part, b, c)))
            assert z["source"][tag] == identity(str(extra.ROOT / part / f"{b}-{c}.json"))
            for k in q.fit.METHODS:
                np.testing.assert_allclose(r["values"][f"{q.MAIN}/{k}"]["seeds"], x["values"][k]["seeds"], atol=1e-12)
            for k in (*paired.COMP, *extra.extra.METHODS, "MC"):
                alt = x["values"][k]["profile"] if k != "MC" else x["mc"]["mean"]
                record = a if k in paired.COMP else z
                assert abs(x["values"]["linked"]["profile"] - alt - record["effects"][tag + "/" + k]["delta"]) < 1e-12
    return a, z


def fmt(x):
    return f"{x * 100:.1f}"


def band(d):
    def number(x):
        return f"{100 * x:.2f}"

    if d["lo"] is None:
        return r"\text{constant}"
    return "$[" + number(d["lo"]) + r",\," + number(d["hi"]) + "]$"


def grid(a, z):
    table = [
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}\toprule",
        r" & & & & \multicolumn{3}{c}{Fixed comparison} && \multicolumn{3}{c}{Further controls}\\",
        r"\cmidrule(lr){5-7}\cmidrule(l){9-11}",
        r"Size & Account & Head & Single & Random & True & True $-$ random & & 32 draws & Self & True $-$ self\\",
        r"\midrule",
    ]
    for b in q.SIZES:
        if b == 8:
            table.append(r"\addlinespace[4pt]")
        for j, c in enumerate(q.ORDER):
            tag = f"{b}/{c}"
            a1 = a["estimates"][tag]["values"]
            z1 = z["cells"][tag]
            line = [f"{b}B" if not j else "", NAMES[c]]
            line.extend(fmt(a1[f"{q.MAIN}/{k}"]["profile"][0]) for k in ("head", "individual", "shuffle", "linked"))
            line.extend(
                [
                    band(a["effects"][tag + "/shuffle"]),
                    "",
                    fmt(z1["mc"]["mean"]),
                    fmt(z1["values"]["self-all"]["profile"]),
                    band(z["effects"][tag + "/self-all"]),
                ]
            )
            table.append(" & ".join(line) + r"\\")
    stage = "Held-out" if a["split"] == "test" else "Development"
    table.extend(
        [
            r"\bottomrule\end{tabular*}",
            r"\caption{"
            + stage
            + r" joint success (\%) using unrotated attention scores. Head selects one coordinate. "
            r"Single fits cross-entropy. Random and True group histories at "
            r"fixed candidate count. The last three columns show the mean over 32 new shuffles, "
            r"the reader that pairs every history with itself and the contrast with this reader. "
            r"Brackets are simultaneous 95\% intervals in points, calculated "
            r"separately for the fixed and subsequent families.}",
            r"\label{tab:qk}\end{table*}",
        ]
    )
    return "\n".join(table) + "\n"


def inventory(a, z):
    part = a["split"]
    table = [
        f"# 位置打分复核 · {part}",
        "",
        f"初始方案 `{q.check()}`。固定比较文件 `{hashof(a)}`。追补比较文件 `{hashof(z)}`。",
        "",
        "按病例来源等权。每项结果的三列依次为独立训练种子 27、37、47。"
        "读出器独立读取每条历史，按每组两次读取得到的联合准确率计分。比例用百分数，差值用百分点。",
        "",
        "## 固定的读出器比较",
        "",
        "|尺寸/表达|组数|来源|输入/读出|27|37|47|均值|逐条命中|两词之外|",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    def values(v):
        return "|".join(f"{y * 100:.3f}" if y is not None else "—" for y in v)

    for key, rec in a["estimates"].items():
        for label, row in rec["values"].items():
            table.append(
                f"|{key}|{rec['n']}|{rec['profiles']}|{label}|" + values([*row["seeds"], *row["profile"]]) + "|"
            )
    for k, (title, doc) in enumerate([("固定比较", a), ("追补比较", z)]):
        table += [
            "",
            f"## {title} · 真实配对减各对照",
            "",
            f"相同的 {a['sources']} 个来源重抽 20,000 次，缺席某项的来源在该项分母中剔除。"
            f"共 {len(doc['effects'])} 项比较，同时 95% 临界值为 {doc['critical']:.5f}。训练种子固定。",
            "",
            "|尺寸/表达/对照|27|37|47|均值|下限|上限|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for label, row in doc["effects"].items():
            table.append(f"|{label}|" + values([*row["seeds"], row["delta"], row["lo"], row["hi"]]) + "|")
        if k:
            table.extend(
                [
                    "",
                    "## 32 次新增打乱",
                    "",
                    "每次在同一候选词数内随机循环置换右侧记录。极值和标准差给出不同排列下的描述性波动。各排列共用训练数据，不能把它们视为独立的新测试集。",
                    "",
                    "|尺寸/表达|最小|均值|最大|标准差|不低于真实配对的次数|",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for key, cell in z["cells"].items():
                m = cell["mc"]
                table.append(
                    f"|{key}|" + values(m[t] for t in ("minimum", "mean", "maximum", "std")) + f"|{m['not_lower']}|"
                )
    return "\n".join(table) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    part = p.parse_args().part
    a, z = verify(part)
    (TEX / "key-values.tex").write_text(grid(a, z))
    (EXP / f"key-readers-{part}.md").write_text(inventory(a, z))
    print(part, hashof(a), hashof(z))
