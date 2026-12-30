"""Is the voice lost by choosing plainer replies, or because the policy no longer looks at the manner?

Proposition 1 of the paper: if training only trades the reward against a KL penalty, separately at every prompt, the log
likelihood ratio of a reply between two manners changes by a constant that is the same for all replies. We score the
stored replies of ``analysis.information`` under the other policy and report, for replies of either policy,

    slope   of the manner's log likelihoods after training on those before, both centered over the four manners of a
            reply and then over the replies to one clinician line. The proposition asks for 1, a policy that ignores
            the manner gives 0.
    bits    2 - H(q(m | reply)) under a uniform prior. Only the policy that wrote a reply is calibrated on it: each
            policy finds the other's replies telling, whichever way they are crossed, so crossed bits prove nothing.

The replies of the untrained policy are the same for all policies (``--common`` scores nothing else).

    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=7 $OCD_PY -m analysis.same_replies score acl21/vanilla-20261207
    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.same_replies report
"""

import argparse
import json
from statistics import mean

import numpy as np

from ocd_bench.store import cached
from patientrsi import evaluate
from patientrsi.protocol import BASE, ROOT, SEEDS

from .cross import EIGHT, OLD
from .information import rows_of
from .sessions import adapter

FOLDER = ROOT / "information"
BATCH = 4  # replies per call, each under four prompts
START = f"{EIGHT if ROOT.name.startswith(EIGHT) else OLD}/base"


def stem(full):
    return full.replace("/", "--")


def method(full):
    """RUN/POLICY without its seed. A checkpoint (RUN/POLICY@N) is a method of its own."""
    name, at, step = full.partition("@")
    return name.rsplit("-", 1)[0] + at + step


def stored(full, kind, part):
    return json.loads((FOLDER / f"{stem(full)}-{kind}-{part}.json").read_text())["result"]


def under(replies, kind, model, tok):
    """Log likelihood of every reply under the four manners at its own case and line, in nats."""
    from patientrsi.speaker import loglik

    out, by, asked = [{} for _ in replies], {}, {}
    for i, r in enumerate(replies):
        by.setdefault((r["context"], r["side"]), []).append(i)
    for r in rows_of(kind):
        asked.setdefault((r["context"], r["side"]), []).append(r)
    for line, rows in asked.items():
        prompts = [tok.encode(evaluate.render(tok, r["messages"]), add_special_tokens=False) for r in rows]
        for start in range(0, len(by[line]), BATCH):
            mine = by[line][start : start + BATCH]
            got = loglik(model, prompts, [replies[i]["tokens"] for i in mine], tok.pad_token_id).tolist()
            for r, row in zip(rows, got, strict=True):
                for i, x in zip(mine, row, strict=True):
                    out[i][f"{r['manner']}|{r['side']}"] = x
    return out


def score(names, kinds, share, common):
    """Replies of every named policy under the untrained one, and replies of the untrained one under every policy."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_per_process_memory_fraction(share)  # the card may be shared with a training
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0}).eval()

    def run(speaker, judge, kind, model):
        replies = stored(speaker, kind, "replies")
        path = FOLDER / f"{stem(speaker)}--by--{stem(judge)}-{kind}.json"
        cached(path, [speaker, judge, kind, replies], lambda: under(replies, kind, model, tok))
        print(speaker, "by", judge, kind, flush=True)

    for full in [] if common else names:
        for kind in kinds:
            run(full, START, kind, base)
    for full in names:
        model = PeftModel.from_pretrained(base, str(adapter(full))).eval()
        for kind in kinds:
            run(START, full, kind, model)
        base = model.unload()


def table(replies, scores):
    """Array [reply, manner] of log likelihoods at the reply's own line."""
    manners = list(dict.fromkeys(r["manner"] for r in replies))
    return np.array([[s[f"{m}|{r['side']}"] for m in manners] for r, s in zip(replies, scores, strict=True)])


def bits(x):
    p = np.exp(x - x.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return np.log2(x.shape[1]) + (p * np.log2(np.maximum(p, 1e-300))).sum(1)


def heard(x):
    """Share of replies for which each manner is the most likely one."""
    return (np.bincount(x.argmax(1), minlength=x.shape[1]) / len(x)).tolist()


def centered(x, groups):
    x = x - x.mean(1, keepdims=True)
    for g in set(groups):
        i = [j for j, h in enumerate(groups) if h == g]
        x[i] -= x[i].mean(0, keepdims=True)
    return x


def compare(replies, before, after, rounds=10000):
    """Bits under both policies and the slope, with a bootstrap over cases."""
    before, after = table(replies, before), table(replies, after)
    groups = [(r["context"], r["side"]) for r in replies]
    own = np.array(["-".join(r["context"].split("-")[:2]) for r in replies])
    x, y = centered(before, groups), centered(after, groups)
    cases = sorted(set(own))
    xy, xx = (np.array([(x[own == c] * z[own == c]).sum() for c in cases]) for z in (y, x))
    pick = np.random.default_rng(0).integers(len(cases), size=(rounds, len(cases)))
    slopes = xy[pick].sum(1) / xx[pick].sum(1)
    return dict(
        before=float(bits(before).mean()), after=float(bits(after).mean()), slope=float(xy.sum() / xx.sum()),
        ci=np.quantile(slopes, [0.025, 0.975]).tolist(),
        heard=heard(before),
        r=float((x * y).sum() / max(np.sqrt((x * x).sum() * (y * y).sum()), 1e-12)),
    )  # fmt: skip


def found(full, kind):
    """Comparison for the replies of the trained and of the untrained policy, as far as they are scored."""
    crossed = lambda a, b: FOLDER / f"{stem(a)}--by--{stem(b)}-{kind}.json"  # noqa: E731
    read = lambda p: json.loads(p.read_text())["result"]  # noqa: E731
    out = {}
    if (p := crossed(full, START)).exists():
        out["trained"] = compare(stored(full, kind, "replies"), read(p), stored(full, kind, "scores"))
    if (p := crossed(START, full)).exists():
        out["untrained"] = compare(stored(START, kind, "replies"), stored(START, kind, "scores"), read(p))
    return out


LOOKS = {  # policy without its seed -> label, color, marker
    "acl21/sft": ("SFT", "VIOLET", "^"),
    "acl21/dpo": ("DPO", "BLUE", "s"),
    "acl21/vanilla": ("Vanilla GRPO", "GREEN", "D"),
    "cross-4b/kl05": ("GRPO, KL 0.05", "GOLD", "p"),
    "cross-4b/kl02": ("GRPO, KL 0.02", "GOLD", "h"),
    "cross-4b/kl01": ("GRPO, KL 0.01", "GOLD", "d"),
    "cross-4b/listen03": ("GRPO, listener 0.3", "RED", "p"),
    "cross-4b/listen1": ("GRPO, listener 1", "RED", "h"),
    "cross-4b/listen3": ("GRPO, listener 3", "RED", "d"),
    "cross-4b/chosen": ("SFT on full rewards", "VIOLET", "s"),
    "cross-4b/chosen2": ("SFT, second round", "VIOLET", "p"),
    "cross-4b/balanced": ("Identity reward", "RED", "v"),
    "cross-4b/sum50_75": ("Sum of two updates", "RED", "o"),
}


def draw(out, target):
    """One row per policy: the slope of every seed on the replies of the untrained policy, with its interval."""
    import matplotlib.pyplot as plt

    from . import acl_figures as style

    rows = {}
    for key, got in out.items():
        name, kind = key.split(", ")
        if kind == "trained" and "untrained" in got and method(name) in LOOKS:
            rows.setdefault(method(name), []).append(got["untrained"])
    order = [m for m in LOOKS if len(rows.get(m, ())) == len(SEEDS)]  # no lucky first seed stands alone
    fig, ax = plt.subplots(figsize=(3.15, 0.55 + 0.21 * len(order)))
    fig.subplots_adjust(left=0.36, right=0.985, bottom=0.42 / fig.get_figheight(), top=0.985)
    for y, m in enumerate(order):
        _, color, marker = LOOKS[m]
        color = getattr(style, color)
        for j, got in enumerate(rows[m]):
            at = y + 0.2 * (j - (len(rows[m]) - 1) / 2)
            ax.plot(got["ci"], [at, at], color=color, lw=1.1, zorder=3)
            ax.plot(got["slope"], at, marker, color=color, ms=4.4, mec="white", mew=0.5, zorder=4)
    ax.axvline(1, color=style.INK, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set(xlim=(0, 2.8), ylim=(len(order) - 0.45, -0.55), xlabel="Sensitivity to the manner")
    ax.set_yticks(range(len(order)), [LOOKS[m][0] for m in order])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    style.save(fig, target)


def report():
    pairs = [p.stem.rsplit("-", 1)[0].split("--by--") for p in FOLDER.glob("*--by--*.json")]
    names = sorted({x.replace("--", "/") for pair in pairs for x in pair} - {START})
    out = {}
    for kind in ("trained", "new"):
        for full in names:
            if got := found(full, kind):
                out[f"{full}, {kind}"] = got
                for who, g in got.items():
                    low, high = g["ci"]
                    print(
                        f"{kind:8s}{full:32s} replies of the {who:9s} policy: bits before {g['before']:.2f} after "
                        f"{g['after']:.2f} slope {g['slope']:.2f} [{low:.2f}, {high:.2f}] r {g['r']:.2f}"
                    )
    for kind in ("trained", "new"):
        for m in dict.fromkeys(map(method, names)):
            seeds = [out[k] for n in names if method(n) == m and (k := f"{n}, {kind}") in out]
            for who in ("trained", "untrained"):
                if here := [s[who] for s in seeds if who in s]:
                    each = {k: round(mean(x[k] for x in here), 2) for k in ("before", "after", "slope", "r")}
                    print("mean", kind, m, len(here), "seeds, replies of the", who, "policy", each)
    (FOLDER / "same_replies.json").write_text(json.dumps(out, indent=1))
    if START.startswith(OLD):
        from .acl_figures import OUTPUT

        draw(out, OUTPUT / "same_replies.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score", "report"))
    p.add_argument("names", nargs="*", help="RUN/POLICY")
    p.add_argument("--kinds", nargs="+", choices=("trained", "new", "case"), default=["trained", "new"])
    p.add_argument("--common", action="store_true", help="score the replies of the untrained policy only")
    p.add_argument("--share", type=float, default=0.17, help="largest part of the card's memory to use")
    args = p.parse_intermixed_args()
    if args.stage == "report":
        return report()
    score(args.names, args.kinds, args.share, args.common)


if __name__ == "__main__":
    main()
