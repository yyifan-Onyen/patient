"""Every result table so far, as one Markdown file (docs/performance/tables.md) plus the main table in LaTeX.

Read-only, CPU. Each metric table evaluates its arms on the same pairs (the intersection of their item ids, minus the
excluded items) and reports, in percent: DA with the half-width of its 95% patient-bootstrap interval; PS per family;
OR at the reference arm's eta (each arm's own eta makes OR incomparable across arms); F; and two collapse measures on
the a/b-side replies: distinct replies per side (of K) and the share of replies whose exact text occurs for
>= ``copy_patients`` different patients. Paired differences use ``analysis.compare.paired`` (the same resampled
patients for both arms). Process and cost tables read the runs' own bookkeeping files. Layout: analysis.table_render.

Usage: ``PYTHONPATH=. $OCD_PY -m analysis.performance legacy/v5/configs/performance.yaml``
"""

import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from analysis.compare import paired
from analysis.table_render import Cell, Row, Table, html, latex, rank
from ocd_bench import config as configuration
from ocd_bench import metrics
from ocd_bench.spec import FAMILIES
from ocd_bench.store import read_json, read_jsonl

GPUS = 2  # every training job of this study holds two GPUs for its whole duration
JUDGES = {"v5": "J_train", "v5_jtest": "J_test", "v3": "J_train", "v3_jtest": "J_test"}


class Results:
    """Records of one view (v5, v5_jtest, v3, v3_jtest) for a set of arms, on the pairs they all share."""

    def __init__(self, ctx: dict[str, Any], view: str, keys: list[str], bounds: list[str] | None = None):
        perf, runs = ctx["perf"], ctx["runs"]
        exclude = ctx["exclude"] if view.startswith("v5") else set()
        self.view, self.folders, self.records = view, {}, {}
        for k in keys:
            run = perf["arms"][k].get(view)
            if run is None:
                continue
            self.folders[k] = runs / run
            self.records[k] = [
                r
                for r in read_jsonl(runs / run / "records.jsonl")
                if r["item_id"] not in exclude and (bounds is None or bounds[0] <= r["patient_id"] <= bounds[1])
            ]
        common = set.intersection(*({r["item_id"] for r in rs} for rs in self.records.values()))
        self.records = {k: [r for r in rs if r["item_id"] in common] for k, rs in self.records.items()}
        self.pairs = len(common)
        ref = self.records[perf["reference"]]
        self.patients = len({r["patient_id"] for r in ref})
        self.eta_ref = own_eta(ref)
        self.rounds, self.seed = int(perf["rounds"]), int(perf["seed"])

    def has(self, k: str) -> bool:
        return k in self.records

    def da(self, k: str) -> Cell:
        rs = self.records[k]
        lo, hi = metrics.bootstrap_standard(rs, own_eta(rs), self.rounds, self.seed)["DA"]
        return pct(metrics.da(rs), sub=f"±{50 * (hi - lo):.1f}")

    def diff(self, a: str, b: str) -> dict[str, Any]:
        return paired(self.records[a], self.records[b], self.eta_ref, self.eta_ref, self.rounds, self.seed)


def own_eta(records: list[dict[str, Any]]) -> float:
    return metrics.eta([r["ps_split"] for r in records if "ps_split" in r])


def pct(x: float | None, sub: str = "") -> Cell:
    return Cell() if x is None else Cell(f"{100 * x:.1f}", sub, round(100 * x, 1))


def pp(d: dict[str, Any]) -> Cell:
    lo, hi = d["ci95"]
    return Cell(f"{100 * d['diff']:+.1f}", f"[{100 * lo:+.1f}, {100 * hi:+.1f}]")


def diversity(folder: Path, records: list[dict[str, Any]], threshold: int) -> tuple[float, float]:
    owner = {r["item_id"]: r["patient_id"] for r in records}
    replies = [x for x in read_jsonl(folder / "replies.jsonl") if x["item_id"] in owner and x["side"] in ("a", "b")]
    sides: dict[tuple[str, str], list[str]] = defaultdict(list)
    patients: dict[str, set[str]] = defaultdict(set)
    for x in replies:
        text = x["text"].strip()
        sides[(x["item_id"], x["side"])].append(text)
        if text:
            patients[text].add(owner[x["item_id"]])
    copied = mean(len(patients.get(x["text"].strip(), ())) >= threshold for x in replies)
    return mean(len(set(v)) for v in sides.values()), copied


def row_groups(ctx: dict[str, Any], spec: list[list[Any]], cells) -> list[tuple[str, list[Row]]]:
    arms, ours = ctx["perf"]["arms"], ctx["perf"]["ours"]
    return [(title, [Row(arms[k]["label"], cells(k), k == ours) for k in keys]) for title, keys in spec]


def metric_table(
    ctx: dict[str, Any], number: int, view: str, rows: list[list[Any]], jtest: bool, caption: str, ranked: bool = True
):
    keys = [k for _, ks in rows for k in ks]
    res, rej = Results(ctx, view, keys), Results(ctx, f"{view}_jtest", keys) if jtest else None
    copies = int(ctx["perf"]["copy_patients"])

    def cells(k: str) -> list[Cell]:
        out = [res.da(k) if res.has(k) else Cell()]
        if rej is not None:
            out.append(rej.da(k) if rej.has(k) else Cell())
        if not res.has(k):
            return out + [Cell() for _ in range(len(FAMILIES) + 4)]
        rs, ps = res.records[k], metrics.family_ps(res.records[k])
        out += [pct(ps.get(f)) for f in FAMILIES]
        out += [
            pct(metrics.over_reaction(rs, res.eta_ref)),
            pct(metrics.share([not ok for r in rs for ok in r["faithful"]])),
        ]
        per_side, copied = diversity(res.folders[k], rs, copies)
        return [*out, Cell(f"{per_side:.2f}", value=round(per_side, 2)), pct(copied)]

    da_cols = ["J_train", "J_test"] if jtest else ["J_train"]
    header = [("DA ↑", da_cols), ("PS by family ↑ (J_train)", list(FAMILIES)), ("Guardrails ↓", ["OR", "F"])]
    header.append(("Diversity", ["Distinct/8 ↑", "Copy ↓"]))
    directions = [1] * len(da_cols) + [1] * len(FAMILIES) + [-1, -1, 1, -1]
    note = f"{res.pairs:,} pairs, {res.patients} patients; OR at θ0's η = {res.eta_ref:.4f}."
    table = Table(number, f"{caption} {note}", header, row_groups(ctx, rows, cells), directions)
    return rank(table) if ranked else table, res, rej


def paired_table(ctx: dict[str, Any], number: int, res: Results, rej: Results, rows: list[list[Any]]) -> Table:
    ours, arms = ctx["perf"]["ours"], ctx["perf"]["arms"]
    out = []
    for k in [k for _, ks in rows for k in ks if k != ours and res.has(k)]:
        d, dj = res.diff(ours, k), rej.diff(ours, k) if rej.has(k) else None
        cells = [pp(d["DA"]), pp(dj["DA"]) if dj else Cell(), pp(d["OR"]), pp(d["F"])]
        out.append(Row(f"Ours − {arms[k]['label']}", cells))
    header = [("ΔDA (pp)", ["J_train", "J_test"]), ("ΔGuardrails (pp, lower = Ours better)", ["OR", "F"])]
    caption = "Paired differences Ours − baseline on development set v5 (95% patient-bootstrap intervals in brackets)."
    return Table(number, caption, header, [("", out)], first="Comparison")


def jtest_table(ctx: dict[str, Any], number: int, rej: Results, rows: list[list[Any]]) -> Table:
    def cells(k: str) -> list[Cell]:
        if not rej.has(k):
            return [Cell() for _ in range(len(FAMILIES) + 1)]
        ps = metrics.family_ps(rej.records[k])
        return [*(pct(ps.get(f)) for f in FAMILIES), pct(metrics.over_reaction(rej.records[k], rej.eta_ref))]

    header = [("PS by family ↑ (J_test)", list(FAMILIES)), ("", ["OR ↓"])]
    caption = f"J_test (Qwen3-14B) re-reading of the same development-set v5 replies; OR at θ0's η = {rej.eta_ref:.4f}."
    return rank(Table(number, caption, header, row_groups(ctx, rows, cells), [1] * len(FAMILIES) + [-1]))


def subset_table(ctx: dict[str, Any], number: int, rows: list[list[Any]]) -> Table:
    keys, ref = [k for _, ks in rows for k in ks], ctx["perf"]["reference"]
    parts = {name: Results(ctx, "v5", keys, bounds) for name, bounds in ctx["perf"]["subsets"].items()}

    def cells(k: str) -> list[Cell]:
        out = []
        for res in parts.values():
            if not res.has(k):
                out += [Cell(), Cell()]
                continue
            out += [pct(metrics.da(res.records[k])), Cell() if k == ref else pp(res.diff(k, ref)["DA"])]
        return out

    header = [(f"{name} ({res.pairs} pairs)", ["DA ↑", "ΔDA vs θ0 (pp)"]) for name, res in parts.items()]
    caption = "Old vs new development patients (dev v5, J_train). Only the old 20 were ever used to choose anything."
    return rank(Table(number, caption, header, row_groups(ctx, rows, cells), [1, 0] * len(parts)))


def likert_table(ctx: dict[str, Any], number: int) -> Table:
    spec, arms, ours = ctx["perf"]["likert"], ctx["perf"]["arms"], ctx["perf"]["ours"]
    out = []
    for k, folder in spec["rows"].items():
        s = read_json(ctx["runs"] / spec["run"] / folder / "summary.json")
        mean_cell = Cell(f"{s['mean']:.2f}", value=round(s["mean"], 2))
        out.append(Row(arms[k]["label"], [Cell(str(s["rated"])), mean_cell, pct(1 - s["share_4_or_5"])], k == ours))
    caption = (
        "Realism on a 1–5 Likert scale in the style of PatientHub/PatientSim, rated by J_test "
        "(development set v3, 60 pairs × 16 replies)."
    )
    return rank(Table(number, caption, [("", ["#Rated", "Mean ↑", "<4 (%) ↓"])], [("", out)], [0, 1, -1]))


def process_tables(ctx: dict[str, Any], number: int) -> tuple[list[Table], dict[str, float]]:
    run = ctx["runs"] / ctx["perf"]["process"]["isft_run"]
    main, kept, total = [], [], {"replies": 0.0, "updates": 0.0, "seconds": 0.0}
    for info in read_json(run / "rounds.json")["rounds"][1:]:
        r = info["round"]
        sel = read_json(run / f"round-{r}" / "rollout" / "selection.json")
        sec = read_json(run / f"round-{r}" / "timing.json")["seconds"]
        extra = sum(b["replies"] for b in sel["resample"])
        tau = sel["threshold"]
        floor = min(tau.values())
        above = ", ".join(f"{f} {v:.3f}" for f, v in sorted(tau.items()) if v > floor)
        cells = [f"{floor:.3f}", above or "—", f"{sel['replies_sampled']:,}", f"{extra:,}"]
        cells += [str(sum(sel["sides_unreachable"].values())), f"{sel['rows']:,}", str(info["updates"])]
        cells += [f"{sec['rollout'] / 60:.1f}", f"{sec['sft'] / 60:.1f}", f"{100 * info['DA']:.1f}"]
        main.append(Row(str(r), [Cell(c) for c in cells]))
        kept.append(Row(str(r), [Cell(f"{sel['kept_by_family'].get(f, 0):,}") for f in ["R0", *FAMILIES]]))
        total["replies"] += sel["replies_sampled"]
        total["updates"] += info["updates"]
        total["seconds"] += sec["rollout"] + sec["sft"]
    header = [("Threshold τ", ["floor", "above floor"]), ("Replies", ["sampled", "resampled"])]
    header += [
        ("", ["Unreachable sides", "SFT rows", "Updates"]),
        ("Minutes", ["rollout", "SFT"]),
        ("", ["Dev DA (v3)"]),
    ]
    caption = "Iterative SFT (rising threshold) per round: training bank v3, 2,000 pairs per round."
    t1 = Table(number, caption, header, [("", main)], first="Round")
    caption2 = "Iterative SFT (rising threshold): SFT rows kept per family and round (R0 = null pairs)."
    t2 = Table(number + 1, caption2, [("Rows kept", ["R0", *FAMILIES])], [("", kept)], first="Round")
    return [t1, t2], total


def runtime_of(adapter: Path) -> tuple[float, int | None]:
    seconds = float(read_json(adapter / "all_results.json")["train_runtime"])
    state = adapter / "trainer_state.json"
    return seconds, read_json(state)["global_step"] if state.exists() else None


def cost_table(ctx: dict[str, Any], number: int, isft: dict[str, float]) -> Table:
    p, runs, ckpts = ctx["perf"]["process"], ctx["runs"], ctx["ckpts"]
    grpo = read_json(runs / p["ours_run"] / "grpo.json")
    log = "".join(f.read_text(errors="ignore") for f in sorted((runs / p["ours_run"] / "logs").glob("grpo-*.log")))
    ours_seconds = float(re.findall(r"'train_runtime': '([\d.]+)'", log)[-1])
    sft_seconds, sft_steps = runtime_of(next((ckpts / p["sft_checkpoint"] / "sft").glob("attempt-*/adapter")))
    dpo_seconds, dpo_steps = runtime_of(ckpts / p["dpo_checkpoint"] / "adapter")
    rows = [
        ("SFT", "0", sft_steps, sft_seconds, False),
        (
            "Iterative SFT (rising threshold, 3 rounds)",
            f"{int(isft['replies']):,}",
            int(isft["updates"]),
            isft["seconds"],
            False,
        ),
        ("DPO (1 round; reuses round-1 rollouts)", "0", dpo_steps, dpo_seconds, False),
        ("Ours", f"{grpo['replies']:,}", grpo["updates"], ours_seconds, True),
    ]
    out = [
        Row(name, [Cell(replies), Cell(str(steps)), Cell(f"{s / 3600:.2f}"), Cell(f"{GPUS * s / 3600:.2f}")], bold)
        for name, replies, steps, s, bold in rows
    ]
    caption = "Training cost (development checks excluded; every job holds 2 GPUs)."
    return Table(number, caption, [("", ["Replies sampled", "Updates", "Wall-clock (h)", "GPU-hours"])], [("", out)])


NOTES = """## 读表说明

- **测试集一次都没跑**：以下全部是开发集结果，用来选方法，不是论文的最终数字。
- **命名**：**Ours** = 我们的整体设计（OCD-Bench 训练库、对照式胜率打分、零对照、忠实门控）用 GRPO 训练；
  对比方法：SFT（模仿合成会谈的病人话轮）、Iterative SFT（原 PatientRSI：每轮自采样、按胜率门槛挑回复做 SFT；
  fixed threshold = g13，rising threshold = G15）、DPO（同一批采样，被选中的回复对同侧胜率最低的回复；
  单种子、单轮、探索性）。
- **数值**：除注明外均为百分数；DA 的下标 ± 为 95% patient-bootstrap 区间的半宽；
  ΔX 为配对差（百分点），方括号为 95% 区间。
  每列<b>加粗</b>（深蓝底）= 最好、<u>下划线</u>（浅蓝底）= 第二好，与 `paper/` 模板的 \\hlfirst / \\hlsecond 对应。
- **DA**：每族 PS 先在患者内平均、再在患者间平均，6 族等权平均；50 = 回复完全不随治疗师做法改变。
  PS = 两侧各 8 条回复两两比较中"往期望方向"的比例（平局记一半）。
- **OR**：零对照（治疗师只是换个说法）中 |PS − 0.5| > η 的比例；一律用 θ0 的 η，各臂自己的 η 不可比。
  **F**：违背病例卡（矛盾或编造）的回复比例；J_test 重读不读忠实性。
- **Distinct/8**：每侧 8 条回复中不同的条数；**Copy**：同一字面回复出现在 ≥ 3 名不同患者中的比例；
  两者衡量回复是否变单一。
- **J_train** = Qwen3-8B（部分读取由 14B 读，与训练奖励相同）；**J_test** = Qwen3-14B（另一套提示）；两者同属 Qwen3。
- 开发集 v5 剔除 14B 检查不合格的 35 对（`runs/ocd_rsi/exclusions/dev_v5_14b_failed_20261207.txt`）；
  Qwen3-8B 与规则提示还没在开发集 v5 上跑（表中 —）。
"""

TEX_CAPTION = (
    "Main results on the development set (60 patients; the test set has not been run). DA and PS are percentages; "
    "the subscript is the half-width of the 95\\% patient-bootstrap interval. OR and F are guardrails (lower is "
    "better); Distinct/8 and Copy measure reply diversity. The \\hlfirst{best} and \\hlsecond{second-best} results "
    "in each column are highlighted."
)


def main() -> None:
    config = configuration.load(sys.argv[1] if len(sys.argv) > 1 else "legacy/v5/configs/performance.yaml")
    perf = config["performance"]
    ctx = {
        "perf": perf,
        "runs": Path(config["paths"]["runs"]),
        "ckpts": Path(config["paths"]["checkpoints"]),
        "exclude": {x for x in Path(perf["dev_v5_exclude"]).read_text().split() if x},
    }
    caption = "Main results on development set v5 (60 patients; 35 pairs that failed the 14B check removed)."
    t1, res, rej = metric_table(ctx, 1, "v5", perf["main_rows"], True, caption)
    tables = [t1, paired_table(ctx, 2, res, rej, perf["main_rows"]), jtest_table(ctx, 3, rej, perf["main_rows"])]
    tables.append(subset_table(ctx, 4, perf["main_rows"]))
    caption = "All arms on development set v3 (20 patients), including the §4.2 gate arms and every round."
    tables.append(metric_table(ctx, 5, "v3", perf["v3_rows"], True, caption)[0])
    tables.append(likert_table(ctx, 6))
    process, isft = process_tables(ctx, 7)
    tables += [*process, cost_table(ctx, 9, isft)]
    caption = "Candidate and learning-rate selection on development set v3 (J_train; chosen = used above)."
    tables.append(metric_table(ctx, 10, "v3", perf["selection_rows"], False, caption, ranked=False)[0])
    sections = {
        1: "## 主表",
        4: "## 稳健性",
        5: "## 开发集 v3 全部臂",
        6: "## 回复真实感",
        7: "## 训练过程与成本",
        10: "## 调参",
    }
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [
        "# OCD-Bench 结果表",
        "",
        f"自动生成于 {stamp}：`PYTHONPATH=. $OCD_PY -m analysis.performance legacy/v5/configs/performance.yaml`。"
        "新结果出来后在 `legacy/v5/configs/performance.yaml` 加上它的文件夹再重跑，不要手改本文件；"
        "表 1 的 LaTeX 版在 `main_table.tex`。",
        "",
        NOTES,
    ]
    for t in tables:
        out += ([sections[t.number], ""] if t.number in sections else []) + html(t)
    repo = Path(config["repo"])
    (repo / perf["out"]).parent.mkdir(parents=True, exist_ok=True)
    (repo / perf["out"]).write_text("\n".join(out))
    (repo / perf["tex"]).write_text("\n".join(latex(t1, TEX_CAPTION, "tab:main_results")))
    print(json.dumps({"written": [perf["out"], perf["tex"]], "tables": len(tables)}))


if __name__ == "__main__":
    main()
