"""Sampling and credit assignment only. TRL computes advantages and the entire objective."""

import time
from statistics import median_low

from ocd_bench import readings, sampling
from ocd_bench.inference.worker import THINK_MARKERS, render
from ocd_bench.spec import NULL, direction
from ocd_bench.store import write_json

from .judge import annotate
from .protocol import CONFIG, PAIRS, TRAIN, K, pool
from .speaker import contexts, lineup, posterior

# Methods that also ask who would have said the reply: name -> which part of the case card the alternatives change.
SPEAKER = {"cross": "both", "cross_style": "style", "cross_case": "case", "cross_add": "both"}
SINGLE = ("vanilla", "vanilla_kl", *SPEAKER)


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
    out = []
    with model.disable_adapter():
        for j, (it, side) in enumerate((it, s) for it in items for s in ("a", "b")):
            line = lineup(cards[it["patient_id"]], cards, SPEAKER[method], seed)
            prompts = contexts(tok, it, side, line)
            out += posterior(model, prompts, completion[j * K : (j + 1) * K], tok.pad_token_id)
    model.train(training)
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
    # Any reply that shows the target behavior outranks any that does not. The speaker only orders the former.
    if method == "cross_add":
        scores = [(s + speaker[j]) / 2 for j, s in zip(idx, scores, strict=True)]
    elif method in SPEAKER:
        scores = [s * (1 + speaker[j]) / 2 for j, s in zip(idx, scores, strict=True)]
    valid = [readings.valid(replies[j]) for j in idx] if method == "no_veto" else r["faithful"]
    return [s if ok else 0.0 for s, ok in zip(scores, valid, strict=True)]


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
