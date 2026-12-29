"""Vanilla GRPO that keeps what a reply tells about who is speaking: anchor the listener, not the speaker.

A KL penalty holds the whole policy close to the untrained one and slows the reaction. Proposition 2 of the paper says
that such training leaves one thing unchanged at its optimum, the likelihood margins of a reply between manners. They
are all that a listener needs who knows the policy and guesses the manner of a reply y to a given line,

    q(m | y) = pi(y | m) / sum over m' of pi(y | m').

We therefore penalize only the change of this listener, gamma * KL(q0(. | y) || q(. | y)), where q0 listens to the
untrained model. A change that all manners share costs nothing, however far it leads from the untrained model. With
respect to log pi(y | m) the gradient is gamma * (q - q0), so the reply gets an extra advantage of gamma * (q0 - q)
under every manner. The loss is summed and divided by the tokens of the batch like the policy loss of GRPO, so with
gamma = 1 a manner that is completely misheard weighs as much as an advantage of one standard deviation.

The listener needs a pass under all four manners, so one reply per four is used and weighted by four. The alternatives
keep the case, the history and the line and change the manner on the card. The trainer is TRL's GRPOTrainer. Its own
step is untouched, and the extra gradient is added before the optimizer step.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.listen --seed 20261207 --weight 1
"""

import argparse

import torch

from ocd_bench.store import cached
from patientrsi import online, train
from patientrsi.protocol import CONFIG, PAIRS, ROOT, SEEDS
from patientrsi.speaker import contexts, lineup

WEIGHTS = {"listen03": 0.3, "listen1": 1.0, "listen3": 3.0}
MICRO = {"cross-4b": 4, "cross-8b": 1}  # as in the runs of Vanilla GRPO of that size
CHUNK = {"cross-4b": 4, "cross-8b": 1}  # prompts per backward pass
SHARE = 4  # one reply in four


def stack(prompts, reply, pad, device):
    """The same reply behind every prompt, left-padded: token ids and attention mask."""
    width = max(map(len, prompts))
    rows = [[pad] * (width - len(p)) + list(p) + list(reply) for p in prompts]
    seen = [[0] * (width - len(p)) + [1] * (len(p) + len(reply)) for p in prompts]
    return torch.tensor(rows, device=device), torch.tensor(seen, device=device)


def divergence(before, after):
    """KL(q0 || q) in nats and q - q0, from the log likelihoods of one reply under every manner."""
    q0, q = before.log_softmax(-1), after.log_softmax(-1)
    return (q0.exp() * (q0 - q)).sum(-1), q.exp() - q0.exp()


def listener(trainer_class):
    """``trainer_class`` with the penalty. ``manners`` maps the tokens of a prompt to those of all four manners."""

    class Listening(trainer_class):
        manners, weight, chunk = None, 1.0, 4

        def said(self, model, ids, seen, length):
            """Log likelihood of the reply behind each prompt, computed as in the policy loss."""
            return self._get_per_token_logps_and_entropies(model, ids, seen, length)[0].float().sum(-1)

        def training_step(self, model, inputs, num_items_in_batch=None):
            index = self._step  # counts microbatches
            loss = super().training_step(model, inputs, num_items_in_batch)
            batch = self.last
            size = batch["completion_ids"].size(0)
            if size >= SHARE:
                picked, factor = [index % size], size
            else:  # microbatches smaller than SHARE: use every SHARE-th reply
                picked, factor = [i for i in range(size) if (index * size + i) % SHARE == 0], SHARE
            for i in picked:
                self.listen(model, batch, i, factor)
            return loss

        def _compute_loss(self, model, inputs):
            self.last = inputs  # the prepared batch, which training_step does not return
            return super()._compute_loss(model, inputs)

        def listen(self, model, batch, i, factor):
            prompt = batch["prompt_ids"][i][batch["prompt_mask"][i].bool()].tolist()
            reply = batch["completion_ids"][i][batch["completion_mask"][i].bool()].tolist()
            if not reply:
                return
            prompts = self.manners[tuple(prompt)]
            ids, seen = stack(prompts, reply, self.processing_class.pad_token_id, batch["prompt_ids"].device)
            scale = self.weight * factor / batch["num_items_in_batch"].clamp(min=1.0)
            plain = self.accelerator.unwrap_model(model)
            with torch.no_grad(), plain.disable_adapter():
                before = self.said(model, ids, seen, len(reply))
            if self.chunk >= len(prompts):
                after = self.said(model, ids, seen, len(reply))
                kl, _ = divergence(before, after)
                self.accelerator.backward(scale * kl)
            else:  # the same gradient with fewer prompts in memory
                with torch.no_grad():
                    after = self.said(model, ids, seen, len(reply))
                kl, push = divergence(before, after)
                for j in range(0, len(prompts), self.chunk):
                    part = slice(j, j + self.chunk)
                    said = self.said(model, ids[part], seen[part], len(reply))
                    self.accelerator.backward(scale * (push[part] * said).sum())
            own = prompts.index(prompt)
            metrics = self._metrics["train"]
            metrics["listener/kl"].append(kl.item())
            metrics["listener/before"].append(before.softmax(-1)[own].item())
            metrics["listener/now"].append(after.detach().softmax(-1)[own].item())

    return Listening


def hearing(rollout, weight, chunk):
    """``online.rollout`` that also tells the trainer how each prompt of the batch reads in the other manners."""

    def build(cards, items, method, seed, run):
        sample = rollout(cards, items, method, seed, run)

        def draw(prompts, trainer):
            step = trainer.state.global_step
            tok, trainer.manners = trainer.processing_class, {}
            trainer.weight, trainer.chunk = weight, chunk
            for item in items[step * PAIRS : (step + 1) * PAIRS]:
                line = lineup(cards[item["patient_id"]], cards, "style", seed)
                for side in ("a", "b"):
                    found = contexts(tok, item, side, line)
                    trainer.manners[tuple(found[0])] = found
            return sample(prompts, trainer)

        return draw

    return build


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strength", choices=WEIGHTS)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)
    size = CONFIG["run"]
    if size not in MICRO:
        raise SystemExit("Set PATIENT_CONFIG to four.yaml or eight.yaml")
    import trl

    name = f"{args.strength}-{args.seed}" + ("-smoke" if args.smoke else "")
    recipe = dict(reward="Vanilla GRPO", listener=WEIGHTS[args.strength], share=SHARE)
    cached(ROOT / name / "recipe.json", recipe, lambda: recipe)
    trl.GRPOTrainer = listener(trl.GRPOTrainer)
    online.rollout = hearing(online.rollout, WEIGHTS[args.strength], CHUNK[size])
    train.train("vanilla", args.seed, smoke=args.smoke, micro=MICRO[size], tag=name)


if __name__ == "__main__":
    main()
