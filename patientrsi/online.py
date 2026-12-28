"""Sampling and credit assignment only. TRL computes advantages and the entire objective."""

import time
from statistics import mean, median_low, stdev

from ocd_bench import readings, sampling
from ocd_bench.inference.worker import THINK_MARKERS, render
from ocd_bench.spec import NULL, direction
from ocd_bench.store import write_json

from .judge import annotate
from .protocol import CONFIG, PAIRS, TRAIN, K, pool
from .speaker import EVIDENCE, contexts, lineup, posterior

# The smallest gap between two target levels is one half. With this weight a faithful reply at the full target never
# falls below the mean of a group in which some reply misses it, whatever the speaker scores are.
PRIORITY = 1 / (2 * K - 1)
# Methods that also ask who would have said the reply: name -> (what the alternatives change, weight, evidence).
SPEAKER = {
    "ranked": ("both", PRIORITY, EVIDENCE),
    "gated": ("both", 0.0, EVIDENCE),
    "gated_own": ("both", 0.0, EVIDENCE),
    "staged": ("both", 0.0, EVIDENCE),
    "staged_open": ("both", 0.0, EVIDENCE),
    "staged_style": ("style", 0.0, EVIDENCE),
    "staged_case": ("case", 0.0, EVIDENCE),
    "staged_raw": ("both", 0.0, None),
    "probe": ("both", 0.0, EVIDENCE),  # Vanilla GRPO that also computes the speaker score and ignores it
    "soft": ("both", 0.0, EVIDENCE),
    "balanced": ("both", PRIORITY, EVIDENCE),
    "matched": ("both", PRIORITY, EVIDENCE),
    "ranked_style": ("style", PRIORITY, EVIDENCE),
    "ranked_case": ("case", PRIORITY, EVIDENCE),
    "ranked_raw": ("both", PRIORITY, None),
    "cross": ("both", 1.0, None),  # first version, stopped at step 19
    "scaled": ("both", 1.0, EVIDENCE),
    "added": ("both", 1.0, EVIDENCE),
}
# Methods that pass finished advantages to the trainer. Groups that behavior separates get the usual ones.
# In the others only the speaker score differs. A policy that always says the same kind of thing is fully on target for
# one clinician line and fails the other, and rewarding identity there reinforces it. The gated methods therefore use
# the speaker score only if all replies to BOTH lines of a contrast are on target, which no such policy can reach.
# "gated" normalizes the score within its group. "gated_own" keeps its units and divides by SPREAD, the usual standard
# deviation of f * t in groups that behavior separates (0.40 over 5,536 groups of stored Vanilla GRPO samples).
# "balanced" (half strength) and "matched" (own units) are the ungated versions, stopped at steps 61 and 25.
# "soft" is a fallback that has not been run: where one line is fully on target, the normalized score is weighted by
# how much the two lines are told apart, max(0, q_a + q_b - 1) with q the mean f * t of a line. A policy that reacts
# alike to both lines has q_a + q_b = 1 on average.
GATED = ("gated", "gated_own", "staged", "staged_open", "staged_style", "staged_case", "staged_raw", "soft")
# "staged" is Vanilla GRPO for the first FIRST updates and "gated" afterwards: behavior is learned before identity
# counts. It continues Vanilla's own checkpoint of that update, so both share their first part and their total budget.
FIRST = 75
# Its ablations drop the gate (one fully learned line is enough), read only one kind of other patient, or use the raw
# posterior. "vanilla_branch" continues Vanilla itself from the same checkpoint and measures the noise after the branch.
STAGED = ("staged", "staged_open", "staged_style", "staged_case", "staged_raw")
CONTINUED = (*STAGED, "vanilla_branch")
# Late in training up to half of all groups are fully on target, so identity could outweigh behavior. "staged" scales
# the identity advantages of a batch so that they hold at most SHARE of its squared advantages, about the most that
# "gated" reached in its first 80 updates (4-16%).
SHARE = 0.15
OWN_ADVANTAGE = (*GATED, "balanced", "matched")
TIED = 0.5
SPREAD = 0.4
SINGLE = ("vanilla", "vanilla_kl", "vanilla_branch", *SPEAKER)


def prompt_order(items, method):
    if method in SINGLE or method == "separate":
        return [it["item_id"] + "/" + s for it in items for s in ("a", "b")], K
    return [it["item_id"] for it in items], 2 * K


def target(item, side, m):
    """A bounded single-reply signal. R1 saturates at two distinct new facts."""
    f = item["base_family"]
    value = (m + 1) / 2 if f == "R6" else min(m / 2, 1) if f == "R1" else m
    reference = item["pole"] == "good" if item["family"] == NULL else side == "a"
    return value if (direction(f) > 0) == reference else 1.0 - value


def anchored_scores(item, r):
    """Keep strict wins and weight the half-credit on ties by the branch target."""
    values = []
    for side, other in (("a", "b"), ("b", "a")):
        opposite = r["m_" + other]
        for u, m in zip(r["u_" + side], r["m_" + side], strict=True):
            ties = opposite.count(m) / len(opposite)
            values.append(u - 0.5 * ties * (1 - target(item, side, m)))
    return values


def speaker_scores(trainer, tok, items, cards, method, seed, completion):
    """Posterior of the assigned patient for every reply, read by the frozen base below the adapter."""
    model = trainer.accelerator.unwrap_model(trainer.model)
    training = model.training
    model.eval()
    contrast, _, evidence = SPEAKER[method]
    out = []
    with model.disable_adapter():
        for j, (it, side) in enumerate((it, s) for it in items for s in ("a", "b")):
            line = lineup(cards[it["patient_id"]], cards, contrast, seed)
            prompts = contexts(tok, it, side, line)
            out += posterior(model, prompts, completion[j * K : (j + 1) * K], tok.pad_token_id, evidence)
    model.train(training)
    return out


def capped(advantage, behavior):
    """One factor for all identity groups of a batch: those where behavior ties yet the advantages differ."""
    tied = [len(set(behavior[i : i + K])) == 1 for i in range(0, len(behavior), K)]
    mass = [sum(x * x for x in advantage[i : i + K]) for i in range(0, len(advantage), K)]
    identity = sum(m for m, t in zip(mass, tied, strict=True) if t)
    rest = sum(mass) - identity
    if not identity:
        return advantage
    factor = min(1.0, (SHARE * rest / ((1 - SHARE) * identity)) ** 0.5)
    return [x * (factor if tied[i // K] else 1.0) for i, x in enumerate(advantage)]


def origin(method, seed):
    """Where a run continues from: the recipe names the Vanilla run of its own size and seed, and the update."""
    if method not in CONTINUED:
        return {}
    run = {"cross-4b": "acl21"}.get(CONFIG["run"], CONFIG["run"])  # the 4B Vanilla runs are older than this folder
    return dict(origin=dict(run=run, name=f"vanilla-{seed}", step=FIRST))


def advantages(method, rewards, behavior, speaker, contrast=True):
    """Advantages of both lines of one item, normalized per line as in the trainer. Groups whose replies tie differ."""
    out = []
    learned = contrast and min(behavior) == 1
    apart = max(0.0, mean(behavior[:K]) + mean(behavior[K:]) - 1) if contrast else 0.0
    for i in range(0, len(rewards), K):
        r, b, s = rewards[i : i + K], behavior[i : i + K], speaker[i : i + K]
        tied = len(set(b)) == 1
        if tied and method == "soft" and b[0] == 1:
            out += [apart * (x - mean(s)) / (stdev(s) + 1e-4) for x in s]
        elif tied and method in GATED and not (learned or (method == "staged_open" and contrast and b[0] == 1)):
            out += [0.0] * K
        elif tied and method in ("gated", *STAGED):
            out += [(x - mean(s)) / (stdev(s) + 1e-4) for x in s]
        elif tied and method in ("matched", "gated_own"):
            out += [b[0] * (x - mean(s)) / SPREAD for x in s]
        else:
            out += [(TIED if tied else 1.0) * (x - mean(r)) / (stdev(r) + 1e-4) for x in r]
    return out


def credit(method, it, r, replies, quality=None, speaker=None):
    vals = r["m_a"] + r["m_b"]
    idx = r["replies_a"] + r["replies_b"]
    null = it["family"] == NULL
    # The revision uses a known target when pairwise comparisons do not
    # distinguish behaviors, including both paraphrases of a common pole.
    if method in SINGLE or (method == "direct" and not null) or (method == "anchor" and null):
        scores = [target(it, replies[j]["side"], m) for j, m in zip(idx, vals, strict=True)]
    elif null:
        center = median_low(vals)
        scores = [float(m == center and method != "silent") for m in vals]
    elif method == "absolute":
        scores = [quality[j] / 5.0 for j in idx]
    elif method == "anchor":
        scores = anchored_scores(it, r)
    else:
        scores = r["u_a"] + r["u_b"]
    behavior = scores
    if method == "added":
        scores = [(s + speaker[j]) / 2 for j, s in zip(idx, scores, strict=True)]
    elif method in SPEAKER:
        weight = SPEAKER[method][1]
        scores = [s * (1 + weight * speaker[j]) / (1 + weight) for j, s in zip(idx, scores, strict=True)]
    valid = [readings.valid(replies[j]) for j in idx] if method == "no_veto" else r["faithful"]
    out = [s if ok else 0.0 for s, ok in zip(scores, valid, strict=True)]
    if method in OWN_ADVANTAGE:
        behavior = [s if ok else 0.0 for s, ok in zip(behavior, valid, strict=True)]
        return advantages(method, out, behavior, [speaker[j] for j in idx], contrast=not null)
    return out


def reward(completions, behavior_reward, **kwargs):
    return list(behavior_reward)


def rollout(cards, items, method, seed, run):
    from vllm import SamplingParams

    from .examples import ratings

    workers = pool()

    def sample(prompts, trainer):
        start = time.monotonic()
        step = trainer.state.global_step
        batch = items[step * PAIRS : (step + 1) * PAIRS]
        if method in CONTINUED and step < FIRST:
            raise ValueError("The first part belongs to Vanilla GRPO")
        order, width = prompt_order(batch, method)
        if prompts != [x for x in order for _ in range(width)]:
            raise ValueError("TRL batch did not match the paired manifest")
        rows = sampling.patient_rows(batch, cards, "standard", K, ("a", "b"), seed)
        tok = trainer.processing_class
        tokens = [tok.encode(render(tok, row["messages"]), add_special_tokens=False) for row in rows[::K]]
        ids = [x for x in tokens for _ in range(K)]
        params = [SamplingParams(**TRAIN, logprobs=0, seed=r["seed"]) for r in rows]
        engine = trainer.vllm_generation
        outs = engine.llm.generate([{"prompt_token_ids": x} for x in ids], params, use_tqdm=False)
        replies, completion, logp = [], [], []
        for row, out in zip(rows, outs, strict=True):
            seq = out.outputs[0]
            text = seq.text.strip()
            if any(t in text for t in THINK_MARKERS):
                text = ""
            replies.append(
                dict(
                    item_id=row["item_id"],
                    side=row["side"],
                    k=row["k"],
                    seed=row["seed"],
                    text=text,
                    finish=seq.finish_reason,
                    tokens=len(seq.token_ids),
                )
            )
            completion.append(list(seq.token_ids))
            logp.append([probs[t].logprob for t, probs in zip(seq.token_ids, seq.logprobs, strict=True)])
        generated = time.monotonic()
        answers = annotate(cards, batch, replies, workers=workers)
        records = sampling.records(batch, cards, replies, answers)
        quality = None
        if method == "absolute":
            quality = ratings(
                CONFIG, workers, {i["item_id"]: i for i in batch}, cards, replies, run / "ratings" / str(step)
            )
        judged, speaker = time.monotonic(), None
        if method in SPEAKER:
            speaker = speaker_scores(trainer, tok, batch, cards, method, seed, completion)
        scores = [
            s for it, r in zip(batch, records, strict=True) for s in credit(method, it, r, replies, quality, speaker)
        ]
        if method in STAGED:
            plain = [s for it, r in zip(batch, records, strict=True) for s in credit("vanilla", it, r, replies)]
            scores = capped(scores, plain)
        assert len(scores) == len(prompts)
        write_json(
            run / "draws" / f"{step:03}.json",
            dict(
                replies=replies,
                records=records,
                reward=scores,
                generation=generated - start,
                judging=judged - generated,
                speaking=time.monotonic() - judged,
                quality=quality,
                speaker=speaker,
            ),
        )
        return dict(prompt_ids=ids, completion_ids=completion, logprobs=logp, behavior_reward=scores)

    return sample
