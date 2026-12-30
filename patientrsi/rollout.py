"""Sampling and rewards of one GRPO update. TRL computes the whole objective."""

import time

from vllm import SamplingParams

from ocd_bench import sampling
from ocd_bench.inference.worker import render
from ocd_bench.store import write_json

from . import rewards, speaker
from .evaluate import reply
from .protocol import LINES, PAIRS, SAMPLING, K


class Rollout:
    """TRL's ``rollout_func``: K replies to each clinician line of an update, with their rewards.

    ``requests(step)`` gives one {messages, seed, ...} row per reply, ``score`` the rewards of the replies.
    """

    def __init__(self, folder):
        self.folder = folder

    def __call__(self, prompts, trainer):
        start = time.monotonic()
        step = trainer.state.global_step
        rows = self.requests(step)
        if prompts != [name for name in self.names(step) for _ in range(K)]:
            raise ValueError("The trainer asked for other lines than the schedule")
        tok = trainer.processing_class
        ids = [x for r in rows[::K] for x in [tok.encode(render(tok, r["messages"]), add_special_tokens=False)] * K]
        params = [SamplingParams(**SAMPLING["train"], logprobs=0, seed=r["seed"]) for r in rows]
        outs = trainer.vllm_generation.llm.generate([dict(prompt_token_ids=x) for x in ids], params, use_tqdm=False)
        outs = [o.outputs[0] for o in outs]
        replies = [reply(r, o) for r, o in zip(rows, outs, strict=True)]
        completions = [list(o.token_ids) for o in outs]
        sampled = time.monotonic()
        scores, notes = self.score(step, replies, completions, trainer)
        times = dict(sampling=sampled - start, scoring=time.monotonic() - sampled)
        write_json(self.folder / f"{step:03}.json", dict(replies=replies, reward=scores, **notes, **times))
        logprobs = [[p[t].logprob for t, p in zip(o.token_ids, o.logprobs, strict=True)] for o in outs]
        return dict(prompt_ids=ids, completion_ids=completions, logprobs=logprobs, score=scores)


class Similar(Rollout):
    """Vanilla GRPO: similarity to the reference turn."""

    def __init__(self, folder, turns, seed):
        from .similarity import Similarity

        super().__init__(folder)
        self.turns, self.seed, self.similarity = turns, seed, Similarity()

    def names(self, step):
        return [str(i) for i in range(step * LINES, (step + 1) * LINES)]

    def requests(self, step):
        return [
            dict(line=int(n), k=k, messages=self.turns[int(n)]["messages"], seed=sampling.row_seed(self.seed, n, k))
            for n in self.names(step)
            for k in range(K)
        ]

    def score(self, step, replies, completions, trainer):
        return self.similarity([r["text"] for r in replies], [self.turns[r["line"]]["text"] for r in replies]), {}


class Contrast(Rollout):
    """Reaction and identity reward on contrasts of clinician lines."""

    def __init__(self, folder, cards, pairs, seed, judge, method):
        super().__init__(folder)
        self.cards, self.pairs, self.seed, self.judge, self.method = cards, pairs, seed, judge, method

    def batch(self, step):
        return self.pairs[step * PAIRS : (step + 1) * PAIRS]

    def names(self, step):
        return [f"{it['item_id']}/{side}" for it in self.batch(step) for side in "ab"]

    def requests(self, step):
        return sampling.patient_rows(self.batch(step), self.cards, "standard", K, ("a", "b"), self.seed)

    def score(self, step, replies, completions, trainer):
        items = self.batch(step)
        check = self.method != "unchecked"
        records = self.judge.records(self.cards, items, replies, None if check else ())
        reactions = rewards.reaction(items, records, replies, check)
        if self.method != "identity":
            return reactions, dict(records=records)
        posteriors = self.identify(items, completions, trainer)
        scores = rewards.advantages(rewards.identity(reactions, posteriors), reactions)
        return scores, dict(records=records, posteriors=posteriors)

    def identify(self, items, completions, trainer):
        """s(y) of every reply under the frozen base below the adapter."""
        model, tok = trainer.accelerator.unwrap_model(trainer.model), trainer.processing_class
        training, out = model.training, []
        model.eval()
        with model.disable_adapter():
            for j, (it, side) in enumerate((it, side) for it in items for side in "ab"):
                line = speaker.lineup(self.cards[it["patient_id"]], self.cards, self.seed)
                contexts = speaker.prompts(tok, it, side, line)
                out += speaker.posterior(model, contexts, completions[j * K : (j + 1) * K], tok.pad_token_id)
        model.train(training)
        return out
