r"""Real content of the teaser and the method figure, as ``\real{name}`` in docs/paper/figures/src/data.tex.

The teaser quotes the replies of the example table and four measures of the main table. The method figure follows one
training contrast: the stored replies of the untrained policy, the marks of the training judge, and the likelihoods of
the identity reward, which are computed once on the CPU.

    bash scripts/run.sh analysis.figures && bash scripts/draw_figures.sh
"""

from itertools import accumulate, groupby
from pathlib import Path
from statistics import mean, stdev

import torch

from ocd_bench.store import cached, read_json
from patientrsi import rewards, speaker
from patientrsi.data import CHUNK, FOLDER
from patientrsi.evaluate import SEEDS, STYLES, design, load_replies
from patientrsi.protocol import CONFIG, POLICY, RUN, RUNS, SEED, K, schedule

from .results import POLICIES, group, spread
from .tables import escape
from .words import words

OUT = Path(CONFIG["repo"]) / "docs/paper/figures/src/data.tex"
SIZE = "4b"
OURS = "merged"  # the policy that the paper calls Reaction GRPO

# The first contrast of the summaries, in file order, with right and wrong replies after both turns whose behavior marks
# we all agree with. The judge errs more often than this example suggests, see the table of the validation.
CONTRAST = "train-009-R8-2"
FOLLOWED = K + 6  # its only reply that corrects the wrong summary

SHARED = 3  # words of a quote are grey if another patient of the four says them in a sequence of this length
ROOM = 104  # characters of a quote


def sequences(tokens):
    return {tuple(tokens[i : i + SHARED]) for i in range(len(tokens) - SHARED + 1)}


def quote(text, others):
    r"""A reply cut to ROOM characters, with \own{...} around the words that no other patient says.

    The first sentence stays. After it, sentences with fewer than SHARED own words are left out if others have more, and
    a sentence that does not fit is cut only if no own sentence is complete."""
    said = set().union(*(sequences(words(t)) for t in others))
    sentences = text.replace("’", "'").replace("? ", "?|").replace(". ", ".|").replace("! ", "!|").split("|")
    marked = []
    for sentence in sentences:
        tokens = sentence.split()
        known = [words(t)[0] if words(t) else "" for t in tokens]
        grey = [False] * len(tokens)
        for i in range(len(tokens) - SHARED + 1):
            if tuple(known[i : i + SHARED]) in said:
                grey[i : i + SHARED] = [True] * SHARED
        marked.append(list(zip(tokens, grey, strict=True)))
    own = [n for n, s in enumerate(marked) if n and sum(not grey for _, grey in s) >= SHARED]
    chosen = [0, *own] if own else list(range(len(marked)))
    kept, used = [], 0
    for n in chosen:
        size = sum(len(token) + 1 for token, _ in marked[n])
        if used + size > ROOM and len(kept) > 1:
            break
        ends = accumulate(len(token) + 1 for token, _ in marked[n])
        kept.append((n, [word for word, end in zip(marked[n], ends, strict=True) if used + end <= ROOM]))
        used += size
    out, last = [], -1
    for n, tokens in kept:
        out += [r"\cut"] if n > last + 1 else []
        for grey, run in groupby(tokens, key=lambda w: w[1]):
            out.append(rf"\{'shared' if grey else 'own'}{{{escape(' '.join(token for token, _ in run))}}}")
        last = n if len(tokens) == len(marked[n]) else -2
    return " ".join(out) + (r"~\cut" if last < len(marked) - 1 else "")


def results():
    """Quotes: the first reply of the first test patient of every manner to an unexplained term, first evaluation seed.
    Then the measures that the figures show."""
    cards, items = design("test")
    out = {}
    for name, row in (("before", "reaction"), ("after", OURS)):
        replies = load_replies("test", POLICIES[SIZE][row], SEEDS[0])[2]
        texts = {}
        for m in STYLES:
            n = next(i for i, it in enumerate(items) if it["family"] == "R7" and cards[it["patient_id"]]["style"] == m)
            texts[m] = replies[(2 * n + 1) * K]["text"]
        for m in STYLES:
            out[f"{name}-{m}"] = quote(texts[m], [t for other, t in texts.items() if other != m])
    for row in ("untrained", "sft", "similarity", "reaction", OURS):
        for key in ("DA", "manner"):
            out[f"{'ours' if row == OURS else row}-{key}"] = f"{100 * spread(group(SIZE, row), key)[0]:.1f}"
    for row in ("untrained", "reaction"):
        out[f"settled-{row}"] = f"{100 * spread(group(SIZE, row), 'settled')[0]:.0f}"
    return out


def likelihoods(item, line, replies):
    """Mean log-likelihood per token of every reply under the untrained policy, for each patient of the lineup."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(POLICY)
    model, out = AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.bfloat16).eval(), []
    for i, side in enumerate("ab"):
        tokens = [[*tok.encode(r["text"]), tok.eos_token_id] for r in replies[i * K : (i + 1) * K]]
        total = speaker.loglik(model, speaker.prompts(tok, item, side, line), tokens, tok.pad_token_id)
        out += (total / torch.tensor([len(t) for t in tokens])).T.tolist()
    return out


def contrast():
    """Rewards and advantages of both groups of the contrast, and the identity score of the reply it follows."""
    cards, pairs = schedule(SEED)
    pairs = list({it["item_id"]: it for it in pairs}.values())
    n = next(i for i, it in enumerate(pairs) if it["item_id"] == CONTRAST)
    item, at, name = pairs[n], n % CHUNK, f"{n - n % CHUNK:04}.json"
    replies = read_json(FOLDER / f"sample-{name}")["result"]["replies"][2 * K * at : 2 * K * (at + 1)]
    records = read_json(FOLDER / f"read-{name}")["result"][at : at + 1]
    if {r["item_id"] for r in records + replies} != {CONTRAST}:
        raise ValueError(f"{name} does not hold {CONTRAST}")
    line = speaker.lineup(cards[item["patient_id"]], cards, SEED)
    known = cached(
        RUNS / RUN / "figures" / f"{CONTRAST}.json",
        [POLICY, item, line, replies],
        lambda: likelihoods(item, line, replies),
    )
    scores, out = rewards.reaction([item], records), {}
    for start, side in ((0, "plus"), (K, "minus")):
        r = scores[start : start + K]
        out[f"r-{side}"] = ",".join(f"{x:.0f}" for x in r)
        out[f"A-{side}"] = ",".join(f"{(x - mean(r)) / stdev(r):.2f}" for x in r)
    posterior = torch.tensor(known[FOLLOWED], dtype=torch.float64).mul(speaker.BETA).softmax(0).tolist()
    out["lineup"] = ",".join(f"{x:.2f}" for x in posterior)
    out["s"] = f"{posterior[0]:.2f}"
    out["r-id"] = f"{rewards.identity(scores[FOLLOWED], posterior[0]):.2f}"
    for i, text in enumerate(r["text"] for r in replies):
        print(i, scores[i], text)
    print([c["style"] for c in line], line[0]["profile"])
    return out


def main():
    found = results() | contrast()
    rows = [rf"\expandafter\def\csname real-{k}\endcsname{{{v}}}" for k, v in found.items()]
    OUT.write_text("% Written by analysis/figures.py. Do not edit.\n" + "\n".join(rows) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
