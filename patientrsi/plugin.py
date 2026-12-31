"""What verl loads from this project: rewards, the advantages of the identity reward, and examples of SFT and DPO.

The trainer, the rollouts and the losses are verl's own. ``train`` names these classes in verl's configuration, and
VERL_USE_EXTERNAL_MODULES makes every process of a run import this file.
"""

import asyncio
import os
import threading
from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq
import torch
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.trainer.ppo import core_algos

from ocd_bench import bench
from ocd_bench.inference.worker import THINK_MARKERS

from . import rewards, speaker
from .protocol import CONFIG
from .server import Remote

if "PATIENT_SEED" in os.environ:  # verl draws the first LoRA weights from the global generator without seeding it
    torch.manual_seed(int(os.environ["PATIENT_SEED"]))


@core_algos.register_adv_est("identity")
def identity_advantages(token_level_rewards, response_mask, index, **_):
    """verl's GRPO advantages, halved where all replies to a line react alike and only identity separates them."""
    out, _ = core_algos.compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, epsilon=1e-4)
    reactions = rewards.reactions(token_level_rewards.sum(-1))
    for line in set(index):
        rows = torch.as_tensor(np.asarray(index) == line, device=out.device)
        if reactions[rows].unique().numel() == 1:
            out[rows] *= rewards.TIED
    return out, out


class Reward(RewardManagerBase):
    """Scores one reply at a time. ``truth`` is the reference turn or the clinician line the reply belongs to."""

    def __init__(self, config, tokenizer, compute_score=None, **_):
        super().__init__(config, tokenizer, compute_score)
        self.ends = {tokenizer.eos_token_id, tokenizer.pad_token_id}

    async def run_single(self, data):
        item = data[0]
        tokens = item.batch["responses"]
        tokens = tokens[: int(item.batch["attention_mask"][-len(tokens) :].sum())].tolist()
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        reply = dict(
            text="" if any(m in text for m in THINK_MARKERS) else text,
            finish="stop" if tokens and tokens[-1] in self.ends else "length",
        )
        truth = item.non_tensor_batch["reward_model"]["ground_truth"]
        return dict(reward_score=await asyncio.to_thread(self.score, truth, reply, tokens), reward_extra_info={})


class Similar(Reward):
    """Vanilla GRPO: similarity to the reference turn, computed on the CPU."""

    def __init__(self, *args, **kwargs):
        from .similarity import Similarity

        super().__init__(*args, **kwargs)
        self.similarity, self.lock = Similarity("cpu"), threading.Lock()

    def score(self, truth, reply, tokens):
        with self.lock:
            return self.similarity([reply["text"]], [truth])[0]


class Contrast(Reward):
    """Reaction and identity reward."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        run = self.config.patient
        self.method, self.seed = run.method, run.seed
        self.judge, self.base = Remote(run.judge, run.judge_address), Remote(CONFIG["policy"], run.base_address)
        self.cards, bank = bench.load(CONFIG, "train")
        self.items = {it["item_id"]: it for it in bank}
        self.contexts = lru_cache(maxsize=64)(self.lineup)

    def score(self, truth, reply, tokens):
        name, side = truth.rsplit("/", 1)
        item, check = self.items[name], self.method != "unchecked"
        asked = [dict(reply, item_id=name, side=side)]
        answers = self.judge.answers(self.cards, [item], asked, None if check else ()).get(0)
        score = rewards.react(item, side, reply, answers, check)
        if self.method != "identity" or not score:  # a reply without reaction reward gets no identity reward
            return score
        return rewards.identity(score, speaker.posterior(self.base.likelihoods(self.contexts(name, side), tokens)))

    def lineup(self, name, side):
        """The same conversation held by each patient of the lineup, as tokens."""
        item = self.items[name]
        line = speaker.lineup(self.cards[item["patient_id"]], self.cards, self.seed)
        return speaker.prompts(self.tokenizer, item, side, line)


def example(prompt, reply):
    """One tokenized reply. Only the reply is learned."""
    return dict(
        input_ids=torch.tensor(prompt + reply),
        position_ids=torch.arange(len(prompt) + len(reply)),
        loss_mask=torch.tensor([0] * len(prompt) + [1] * len(reply)),
    )


class Turns(torch.utils.data.Dataset):
    """Examples of SFT."""

    def __init__(self, parquet_files, **_):
        self.rows = pq.read_table(parquet_files).to_pylist()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return example(self.rows[i]["prompt"], self.rows[i]["reply"])


class Pairs(Turns):
    """Examples of DPO: the chosen and the rejected reply. ``reference`` maps a pair to their untrained likelihoods."""

    reference = None

    def unique(self):
        """The rows without repetition, in the order of their numbers."""
        rows = {r["pair"]: r for r in self.rows}
        return [rows[n] for n in sorted(rows)]

    def pair(self, row):
        return [example(row["prompt"], row[k]) for k in ("chosen", "rejected")]

    def __getitem__(self, i):
        row = self.rows[i]
        known = self.reference[row["pair"]]
        return [x | dict(reference=torch.tensor([v])) for x, v in zip(self.pair(row), known, strict=True)]
