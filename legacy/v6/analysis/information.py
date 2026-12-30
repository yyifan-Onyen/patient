"""How much does a reply tell about who speaks, and how much about what the clinician said? No reader is involved.

Each of 24 development cases is played in four manners and hears both versions of a clinician line, with one history.
A policy knows how likely each of its replies is under all eight prompts, so the information that the reply carries can
be computed instead of being estimated by a reader or a classifier. With replies y drawn from the policy itself,

    voice    = E log2 pi(y | m, l) / mean over m' of pi(y | m', l)     at most 2 bits (four manners)
    reaction = E log2 pi(y | m, l) / mean over l' of pi(y | m, l')     at most 1 bit  (two lines)

``observer`` is how often the most likely of the four manners is the true one. Nobody who sees only the reply and knows
the context can do better on average, so it bounds every reader. Replies are drawn at temperature 1 without truncation,
as in training.

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.information sample acl21/base --fraction 0.2
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.information score acl21/base
    $OCD_PY -m analysis.information report
"""

import argparse
import json
from math import log
from statistics import mean

import numpy as np

from ocd_bench import sampling
from ocd_bench.store import cached
from patientrsi import evaluate
from patientrsi.protocol import BASE, EXP, ROOT, SEEDS, TRAIN

from . import unseen
from .acl_stats import paired
from .acl_tables import write
from .cross import EIGHT, FOUR, OLD, RUNS
from .new_seeds import NEW
from .remind import remind
from .sessions import adapter

DRAWS, SEED, SIDES = 2, 20261230, ("a", "b")
KINDS = ("trained", "new", "note")  # note: new manners, repeated right before the reply
FOLDER = ROOT / "information"


def rows_of(kind):
    """One prompt per context, manner and line, in a fixed order. For "case" the card varies instead of the manner."""
    if kind == "case":
        from .card_use import rows

        return rows()
    cards, bank = evaluate.design("dev", "persona")
    rows = [r for r in sampling.patient_rows(bank, cards, "standard", 1, SIDES, SEED)]
    own = [dict(r, manner=r["item_id"].rsplit("_", 1)[1]) for r in rows]
    rows = own if kind == "trained" else unseen.swap(rows)
    if kind == "note":
        rows = remind(rows, lambda r: unseen.NEW[r["manner"]])
    return [dict(r, context=r["item_id"].rsplit("_", 1)[0]) for r in rows]


def sample(full, kind, made):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    rows = rows_of(kind)

    def compute():
        if not made:
            EXP["rank"] = unseen.RANK
            made.append((evaluate.Generator(FRACTION[0]), {}))
        engine, ids = made[0]
        folder = adapter(full)
        lora = LoRARequest(full, ids.setdefault(full, len(ids) + 1), str(folder)) if folder else None
        prompts = [evaluate.render(engine.tok, r["messages"]) for r in rows for _ in range(DRAWS)]
        params = [
            SamplingParams(**TRAIN, logprobs=0, seed=sampling.row_seed(SEED, r["item_id"], r["side"], k))
            for r in rows
            for k in range(DRAWS)
        ]
        outs = [o.outputs[0] for o in engine.engine.generate(prompts, params, lora_request=lora, use_tqdm=False)]
        keys = [(r["context"], r["manner"], r["side"]) for r in rows for _ in range(DRAWS)]
        return [
            dict(
                context=c, manner=m, side=s, tokens=list(o.token_ids), text=o.text, sampled=float(o.cumulative_logprob)
            )
            for (c, m, s), o in zip(keys, outs, strict=True)
        ]

    return cached(
        FOLDER / f"{full.replace('/', '--')}-{kind}-replies.json", [full, str(adapter(full)), TRAIN, rows], compute
    )


FRACTION = [0.2]


def needed(replies, manner, side):
    """The replies that are scored under this prompt: to the same line by anyone, to the other line by this manner."""
    return [i for i, r in enumerate(replies) if r["side"] == side or r["manner"] == manner]


def score(full, kind, model, tok):
    """For each reply its log likelihood under four manners and two lines, in nats."""
    from patientrsi.speaker import loglik

    rows, replies = rows_of(kind), sample(full, kind, None)

    def compute():
        out = [{} for _ in replies]
        by = {}
        for i, r in enumerate(replies):
            by.setdefault(r["context"], []).append(i)
        for n, r in enumerate(rows):
            mine = by[r["context"]]
            pick = [mine[j] for j in needed([replies[i] for i in mine], r["manner"], r["side"])]
            prompt = tok.encode(evaluate.render(tok, r["messages"]), add_special_tokens=False)
            got = loglik(model, [prompt], [replies[i]["tokens"] for i in pick], tok.pad_token_id)[0].tolist()
            for i, x in zip(pick, got, strict=True):
                out[i][f"{r['manner']}|{r['side']}"] = x
            if n % 384 == 0:
                print(full, kind, n, len(rows), flush=True)
        return out

    return cached(FOLDER / f"{full.replace('/', '--')}-{kind}-scores.json", [full, kind, replies], compute)


def logmean(x):
    x = np.asarray(x)
    return x.max() + log(np.exp(x - x.max()).mean())


def measures(replies, scores):
    """Per reply: bits about the manner, bits about the line, bits of the reply itself, and the best guess."""
    manners = list(dict.fromkeys(r["manner"] for r in replies))
    out = []
    for r, s in zip(replies, scores, strict=True):
        own = s[f"{r['manner']}|{r['side']}"]
        under = [s[f"{m}|{r['side']}"] for m in manners]
        best = [m for m, x in zip(manners, under, strict=True) if x == max(under)]
        out.append(
            dict(
                case="-".join(r["context"].split("-")[:2]),
                voice=(own - logmean(under)) / log(2),
                reaction=(own - logmean([s[f"{r['manner']}|{x}"] for x in SIDES])) / log(2),
                entropy=-own / log(2),
                observer=(r["manner"] in best) / len(best),
                tokens=len(r["tokens"]),
            )
        )
    return out


def summary(found):
    """Mean over cases and the 95% interval of a bootstrap over cases."""
    cases = sorted({r["case"] for r in found})
    draws = np.random.default_rng(0).integers(len(cases), size=(10000, len(cases)))
    out = {}
    for key in ("voice", "reaction", "entropy", "observer", "tokens"):
        x = np.array([mean(r[key] for r in found if r["case"] == c) for c in cases])
        out[key] = dict(
            mean=float(x.mean()), ci=np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist(), cases=x.tolist()
        )
    return out


SCALE, DIGITS = dict(observer=100), dict(voice=2, reaction=2, observer=0, entropy=1)
ROWS = {
    "Qwen3-4B": {
        "Untrained": [f"{OLD}/base"],
        "SFT": [f"{OLD}/sft-{s}" for s in SEEDS],
        "DPO": [f"{OLD}/dpo-{s}" for s in SEEDS],
        "Vanilla GRPO": [f"{OLD}/vanilla-{s}" for s in SEEDS],
        r"\quad seeds 4 to 6": [f"{FOUR}/vanilla-{s}" for s in NEW],
        "Intervention 3": [f"{FOUR}/balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"{FOUR}/sum50_75-{s}" for s in SEEDS],
    },
    "Qwen3-8B": {
        "Untrained": [f"{EIGHT}/base"],
        "Vanilla GRPO": [f"{EIGHT}/vanilla-{s}" for s in SEEDS],
        "Intervention 3": [f"{EIGHT}/balanced-{s}" for s in SEEDS],
        "Sum of two updates": [f"{EIGHT}/sum50_75-{s}" for s in SEEDS],
    },
}


def table(got):
    """One row per policy, averaged over its seeds. A row appears once all its runs are scored for both manner sets."""

    def entry(names, kind):
        found = [got.get(f"{n.replace('/', '--')}-{kind}") for n in names]
        return found if all(found) else None

    def values(found, *keys):
        if not found:
            return ["--"] * len(keys)
        return [f"{mean(x[k]['mean'] for x in found) * SCALE.get(k, 1):.{DIGITS[k]}f}" for k in keys]

    def change(found, start):
        each = [dict(enumerate(x["voice"]["cases"])) for x in (*found, *start)]
        d = paired(each[:-1], each[-1:] * len(found))
        return rf"${d['delta']:+.2f}$ $[{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]$"

    body = []
    for size, rows in ROWS.items():
        ready = {x: n for x, n in rows.items() if entry(n, "trained") and entry(n, "new")}
        if "Untrained" not in ready:
            continue
        body += [r"\midrule", rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{size}}}}} \\"]
        start = entry(ready["Untrained"], "trained")
        for label, names in ready.items():
            voice, *rest = values(entry(names, "trained"), "voice", "observer", "reaction", "entropy")
            diff = "" if label == "Untrained" else change(entry(names, "trained"), start)
            other = [x for kind in ("new", "note") for x in values(entry(names, kind), "voice", "observer")]
            body.append(" & ".join([label, voice, diff, *rest, *other]) + r" \\")
    return [
        r"\begin{table*}[t]",
        r"\caption{Information in the replies, computed from the likelihoods of each policy (24 development cases, "
        r"mean over seeds). Manner is what a reply tells about the four manners, at most 2 bits, and Diff.\ is the "
        r"difference to the untrained patient with a 95\% interval over cases. Observer is how often (\%) an ideal "
        r"observer who knows the policy names the manner, where chance is 25\%. Line is what a reply tells about "
        r"which of two clinician lines it answers, at most 1 bit. Entropy is that of a whole reply in bits. The last "
        r"two columns repeat the manner right before the reply. At 8B, the identity reward and the sum add notes that "
        r"name the manner (Appendix~\ref{app:sum-eight}), so their bits do not show that the spoken words keep the "
        r"voice.}\label{tab:information}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{\textbf{Trained manners}} & \multicolumn{2}{c}{\textbf{New manners}} & "
        r"\multicolumn{2}{c}{\textbf{New, repeated}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
        r"\textbf{Policy} & Manner & Diff. & Observer & Line & Entropy & Manner & Observer & Manner & Observer \\",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def rewarded(full, kind):
    """Do the replies that earn the full reward say less about the manner? Compared within each prompt context, so that
    lines on which every reply succeeds do not count. The training reader grades the stored replies."""
    from patientrsi.protocol import pool

    from .choose import grade

    folder, stem = RUNS / FOUR / "information", f"{full.replace('/', '--')}-{kind}"
    replies = json.loads((folder / f"{stem}-replies.json").read_text())["result"]
    scores = json.loads((folder / f"{stem}-scores.json").read_text())["result"]
    cards, bank = evaluate.design("dev", "persona")
    old = {r["context"]: r["item_id"] for r in rows_of("trained")}  # any manner, since the reader sees only the case
    asked = [
        dict(item_id=old[r["context"]], side=r["side"], k=i, text=r["text"].strip(), finish="stop")
        for i, r in enumerate(replies)
    ]
    items = [it for it in bank if it["item_id"] in set(old.values())]
    rewards = cached(folder / f"{stem}-rewards.json", asked, lambda: grade(items, cards, asked, pool()))
    got = measures(replies, scores)
    return within(
        [dict(m, line=(r["context"], r["side"]), reward=x) for m, r, x in zip(got, replies, rewards, strict=True)]
    )


LINES = {
    "R1": ("New facts", "Open question", "Closed question"),
    "R4": ("Emotion", "Invite discussion", "Redirect"),
    "R5": ("Disclosure", "Normalize", "Express judgment"),
    "R6": ("Change talk", "Support autonomy", "Confront"),
    "R7": ("Clarification", "Plain language", "Jargon"),
    "R8": ("Correction", "Accurate summary", "Faulty summary"),
}
EASY = 0.85  # share of full rewards from which on a line asks for almost no change


def signal():
    """Per behavior and clinician line: the share of training groups of Vanilla GRPO (4B, all seeds and updates) whose
    replies earned different rewards. All other groups have no gradient."""
    found = {}
    for seed in SEEDS:
        for path in sorted((RUNS / OLD / f"vanilla-{seed}" / "draws").glob("*.json")):
            got, groups = json.loads(path.read_text()), {}
            got = got.get("result", got)  # the first seeds stored the bare result
            for r, x in zip(got["replies"], got["reward"], strict=True):
                groups.setdefault((r["item_id"], r["side"]), set()).add(float(x))
            for (item, side), rewards in groups.items():
                found.setdefault((item.split("-")[2], side), []).append(len(rewards) > 1)
    return {k: mean(v) for k, v in found.items()}


def by_line():
    """Information about the manner per behavior and clinician line: rewarded and other replies of the untrained
    patient, and all replies of Vanilla GRPO. Values average replies, and seeds have the same number of replies."""
    folder, out = RUNS / FOUR / "information", {}

    def load(full, kind, part):
        return json.loads((folder / f"{full.replace('/', '--')}-{kind}-{part}.json").read_text())["result"]

    for kind in ("trained", "new"):
        base, *trained = (
            list(zip(replies, measures(replies, load(n, kind, "scores")), strict=True))
            for n in (f"{OLD}/base", *(f"{OLD}/vanilla-{s}" for s in SEEDS))
            for replies in [load(n, kind, "replies")]
        )
        rewards = load(f"{OLD}/base", kind, "rewards")
        for family in LINES:
            for side in SIDES:
                here = lambda r, family=family, side=side: r["side"] == side and f"-{family}-" in r["context"]  # noqa: E731
                full = [m["voice"] for (r, m), x in zip(base, rewards, strict=True) if here(r) and x == 1]
                rest = [m["voice"] for (r, m), x in zip(base, rewards, strict=True) if here(r) and x < 1]
                after = [m["voice"] for seed in trained for r, m in seed if here(r)]
                out[kind, family, side] = dict(
                    share=len(full) / (len(full) + len(rest)), full=mean(full), rest=mean(rest), all=mean(full + rest),
                    after=mean(after),
                )  # fmt: skip
    return out


def line_table(got, share):
    body = []
    for family, (name, *lines) in LINES.items():
        for side, line in zip(SIDES, lines, strict=True):
            cells = [name if side == "a" else "", line, f"{100 * share[family, side]:.0f}"]
            for kind in ("trained", "new"):
                x = got[kind, family, side]
                cells += [f"{100 * x['share']:.0f}", *(f"{x[k]:.2f}" for k in ("full", "rest", "after"))]
            body.append(" & ".join(cells) + r" \\")
    return [
        r"\begin{table*}[t]",
        r"\caption{Information about the manner (bits, at most 2) per behavior and clinician line (4B, 24 development "
        r"cases). Full is the share (\%) of replies of the untrained patient that earn the full reward from the "
        r"training reader. The next two columns split its replies by that reward. Vanilla averages all replies of "
        r"three seeds, and Signal is the share (\%) of its training groups with a gradient, that is, with different "
        r"rewards.}\label{tab:rewarded}",
        r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccccccccc@{}}",
        r"\toprule",
        r" & & & \multicolumn{4}{c}{\textbf{Trained manners}} & \multicolumn{4}{c}{\textbf{New manners}} \\",
        r"\cmidrule(lr){4-7}\cmidrule(l){8-11}",
        r"\textbf{Behavior} & \textbf{Clinician turn} & Signal" + 2 * " & Full & Rewarded & Others & Vanilla" + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def within(found):
    """Mean of each group and the difference between full rewards and the rest inside a line, with a case bootstrap."""
    lines = {}
    for r in found:
        lines.setdefault((r["case"], r["line"]), ([], []))[r["reward"] == 1].append(r)
    out = dict(share=mean(r["reward"] == 1 for r in found))
    for key in ("voice", "observer"):
        by = {}
        for (case, _), (rest, full) in lines.items():
            if rest and full:
                by.setdefault(case, []).append(mean(r[key] for r in full) - mean(r[key] for r in rest))
        cases = np.array([mean(v) for v in by.values()])
        draws = np.random.default_rng(0).integers(len(cases), size=(10000, len(cases)))
        out[key] = dict(
            full=mean(r[key] for r in found if r["reward"] == 1), rest=mean(r[key] for r in found if r["reward"] < 1),
            delta=float(cases.mean()), ci=np.quantile(cases[draws].mean(1), [0.025, 0.975]).tolist(),
        )  # fmt: skip
    return out


def report():
    out = {}
    for path in sorted(p for run in (FOUR, EIGHT) for p in (RUNS / run / "information").glob("*-scores.json")):
        stem = path.name.removesuffix("-scores.json")
        replies = json.loads((path.parent / f"{stem}-replies.json").read_text())["result"]
        scores = json.loads(path.read_text())["result"]
        gap = mean(abs(s[f"{r['manner']}|{r['side']}"] - r["sampled"]) for r, s in zip(replies, scores, strict=True))
        out[stem] = got = summary(measures(replies, scores))
        cell = lambda k, got=got: f"{got[k]['mean']:.2f} [{got[k]['ci'][0]:.2f}, {got[k]['ci'][1]:.2f}]"  # noqa: E731
        print(
            f"{stem:42s} voice {cell('voice')} reaction {cell('reaction')} observer {cell('observer')} "
            f"entropy {cell('entropy')} tokens {got['tokens']['mean']:.0f} | two engines differ by {gap:.2f} nats"
        )
    (RUNS / FOUR / "information" / "summary.json").write_text(json.dumps(out, indent=1))
    write("information", table(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sample", "score", "rewarded", "report"))
    p.add_argument("names", nargs="*", help="RUN/POLICY")
    p.add_argument("--kinds", nargs="+", choices=(*KINDS, "case"), default=["trained", "new"])
    p.add_argument("--fraction", type=float, default=0.2)
    args = p.parse_args()
    if args.stage == "report":
        return report()
    if args.stage == "rewarded":
        for full in args.names:
            for kind in args.kinds:
                print(full, kind, json.dumps(rewarded(full, kind)), flush=True)
        got = by_line()
        for kind in ("trained", "new"):
            easy = [x for (k, *_), x in got.items() if k == kind and x["share"] >= EASY]
            print(kind, len(easy), "easy lines", {k: round(mean(x[k] for x in easy), 2) for k in ("all", "after")})
        share = signal()
        for kind in ("trained", "new"):
            lost = {k[1:]: 1 - x["after"] / x["all"] for k, x in got.items() if k[0] == kind}
            r = np.corrcoef([share[k] for k in lost], list(lost.values()))[0, 1]
            print(kind, "lost", {"/".join(k): round(v, 2) for k, v in lost.items()}, "correlation", round(r, 2))
        write("rewarded", line_table(got, share))
        return
    if args.stage == "sample":
        FRACTION[0], made = args.fraction, []
        for full in args.names:
            for kind in args.kinds:
                got = sample(full, kind, made)
                print(
                    full, kind, len(got), "replies", round(mean(len(r["tokens"]) for r in got), 1), "tokens", flush=True
                )
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    for full in args.names:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
        if folder := adapter(full):
            model = PeftModel.from_pretrained(model, str(folder))
        model.eval()
        for kind in args.kinds:
            score(full, kind, model, tok)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
