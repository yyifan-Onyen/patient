"""DPO with the loop, optimizer and checkpoints of verl's SFT trainer, which only lacks the loss.

An example is a pair of replies to one clinician line. Both stay in one microbatch, chosen first. The reference is the
untrained policy. It never changes, so its log-likelihoods are computed once, before the first update.
"""

from functools import partial

import torch
from torch.nn.functional import logsigmoid
from verl.trainer.sft_trainer import SFTTrainer
from verl.utils import tensordict_utils as tu
from verl.utils.distributed import destroy_global_process_group, initialize_global_process_group


def likelihoods(log_probs, mask):
    """Log-likelihood of every reply. verl stores at each token the log-probability of the next one."""
    lengths = mask.offsets().diff().tolist()
    learned = log_probs.values() * torch.roll(mask.values(), -1)
    return torch.stack([x.sum() for x in learned.split(lengths)])


def dpo_loss(model_output, data, dp_group=None, *, beta, pairs):
    """-log sigmoid(beta * (margin of the policy - margin of the reference)), averaged over the pairs of an update."""
    gain = likelihoods(model_output["log_probs"], data["loss_mask"]) - data["reference"].values()
    return -logsigmoid(beta * (gain[0::2] - gain[1::2])).sum() / pairs, {}


class PreferenceTrainer(SFTTrainer):
    def _build_engine(self):
        super()._build_engine()
        loss = partial(dpo_loss, beta=self.config.patient.beta, pairs=self.config.data.train_batch_size)
        self.training_client.set_loss_fn(loss)

    def _build_dataloader(self):
        super()._build_dataloader()
        self.train_dataloader.collate_fn = self.collate

    def collate(self, pairs):
        return self.collate_fn([reply for pair in pairs for reply in pair])

    def _init_engine(self):
        super()._init_engine()
        self.train_dataset.reference = self.reference()

    def reference(self):
        """Pair -> log-likelihoods of its two replies under the untrained policy."""
        pairs, size, out = self.train_dataset.unique(), self.config.data.train_batch_size, {}
        options = {k: self.config.data[k] for k in ("use_dynamic_bsz", "micro_batch_size_per_gpu", "pad_mode")}
        options |= dict(use_remove_padding=self.config.model.use_remove_padding, temperature=1.0)
        options |= dict(pad_token_id=self.model_config.tokenizer.pad_token_id)
        for start in range(0, len(pairs), size):
            some = [self.train_dataset.pair(row) for row in pairs[start : start + size]]
            missing = size - len(some)  # verl wants full microbatches
            batch = self.collate(some + some[:1] * missing)
            data = tu.get_tensordict(batch, options | dict(compute_loss=False, no_lora_adapter=True))
            found = self.training_client.infer_batch(data)["log_probs"]
            values = likelihoods(found, batch["loss_mask"]).view(-1, 2).tolist()
            out |= {row["pair"]: v for row, v in zip(pairs[start : start + size], values, strict=False)}
        return out


def run_dpo(config):
    initialize_global_process_group()
    PreferenceTrainer(config=config).fit()
    destroy_global_process_group()
