"""How much a reply tells about who speaks and about what the clinician said, from the policy's own likelihoods.

No judge is involved. Each of 24 development patients is played in four manners of speaking and hears both versions of
six clinician turns. A policy knows how likely each of its replies y is under every prompt, so with y ~ pi(. | m, a)

    manner   = E log2 pi(y | m, a) / mean over m' of pi(y | m', a)    at most 2 bits
    turn     = E log2 pi(y | m, a) / mean over a' of pi(y | m, a')    at most 1 bit
    observer = how often the most likely of the four manners is the true one, at best 100% and by chance 25%

``new`` replaces the four manners by four that no policy saw in training. Replies are drawn at temperature 1.

    MODULE=analysis.information bash scripts/patient.sh 4b 6 acl21/base reaction-4b/merged-20261207 ...
"""

import argparse
from collections import defaultdict
from functools import cached_property
from math import log
from statistics import mean

import numpy as np

from ocd_bench.inference.worker import render
from ocd_bench.prompts import patient_messages
from ocd_bench.sampling import row_seed
from ocd_bench.spec import NULL
from ocd_bench.store import cached, file_digest, read_json
from patientrsi.evaluate import STYLES, Generator, adapter, design, locate
from patientrsi.protocol import POLICY, RUNS, SAMPLING

CASES, DRAWS, SEED, SIDES = 24, 2, 20261230, ("a", "b")
# Fixed on 2026-12-28, before any reply was sampled. Same form as the four trained descriptions.
NEW = {
    "talkative": "talks a lot; adds side details and small stories and drifts away from the question",
    "formal": "polite and formal; chooses careful, precise words and avoids casual expressions",
    "anxious": "tense and unsure; hesitates, doubts own words and asks whether things are all right",
    "joking": "keeps a distance with humor; makes dry jokes and ironic remarks, also about own problems",
}
KINDS = {"trained": STYLES, "new": NEW}


def prompts(kind):
    """One row per patient, clinician turn and manner. Only the description of the manner differs within a turn."""
    cards, items = design("dev")
    chosen = sorted(cards)[:CASES]
    rows = []
    for it in items:
        if it["patient_id"] not in chosen or it["family"] == NULL:
            continue
        for old, (name, text) in zip(STYLES, KINDS[kind].items(), strict=True):
            for side in SIDES:
                card = dict(cards[it["patient_id"]], style=old)
                system, *rest = patient_messages(card, it["prefix"], it["line_" + side], "standard")
                if system["content"].count(STYLES[old]) != 1:
                    raise ValueError("The manner must be described exactly once")
                system = dict(system, content=system["content"].replace(STYLES[old], text))
                rows.append(
                    dict(
                        patient=it["patient_id"],
                        item=it["item_id"],
                        manner=name,
                        side=side,
                        messages=[system, *rest],
                    )
                )
    return rows


class Scorer:
    """Likelihoods under a policy, with the base model loaded once."""

    @cached_property
    def base(self):
        import torch
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(POLICY, dtype=torch.bfloat16, device_map="cuda").eval()

    def score(self, tok, rows, replies, weights):
        """Per reply, its log-likelihood under the prompts it is compared with: the same turn in all four manners, and
        the other turn in its own manner."""
        from peft import PeftModel

        from patientrsi.speaker import loglik

        model = PeftModel.from_pretrained(self.base, weights).eval() if weights else self.base
        said, out = defaultdict(list), [{} for _ in replies]
        for i, r in enumerate(replies):
            said[r["item"]].append(i)
        for row in rows:
            pick = [
                i
                for i in said[row["item"]]
                if replies[i]["side"] == row["side"] or replies[i]["manner"] == row["manner"]
            ]
            context = tok.encode(render(tok, row["messages"]), add_special_tokens=False)
            found = loglik(model, [context], [replies[i]["tokens"] for i in pick], tok.pad_token_id)[0].tolist()
            for i, value in zip(pick, found, strict=True):
                out[i][f"{row['manner']}|{row['side']}"] = value
        if weights:
            self.base = model.unload()
        return out


def path(policy, kind):
    folder, name = locate(policy)
    return RUNS / folder / "information" / f"{name}-{kind}.json"


def compute(policy, kind, generator, scorer):
    rows, weights = prompts(kind), adapter(policy)

    def run():
        asked = [
            dict(r, seed=row_seed(SEED, f"{r['item']}_{r['manner']}", r["side"], k)) for r in rows for k in range(DRAWS)
        ]
        outs = generator.outputs(asked, "train", weights, logprobs=0)
        replies = [
            dict({k: r[k] for k in ("patient", "item", "manner", "side")}, tokens=list(o.token_ids), text=o.text)
            for r, o in zip(asked, outs, strict=True)
        ]
        scores = scorer.score(generator.engine.get_tokenizer(), rows, replies, weights)
        own = [s[f"{r['manner']}|{r['side']}"] for r, s in zip(replies, scores, strict=True)]
        gap = mean(abs(a - o.cumulative_logprob) / len(o.token_ids) for a, o in zip(own, outs, strict=True))
        print(policy, kind, f"mean gap to the sampler {gap:.4f} nats per token", flush=True)
        return [dict(r, scores=s) for r, s in zip(replies, scores, strict=True)]

    key = file_digest(weights / "adapter_model.safetensors") if weights else locate(policy)[1]
    return cached(path(policy, kind), [key, POLICY, SAMPLING["train"], rows], run)


def logmean(values):
    x = np.asarray(values)
    return x.max() + log(np.exp(x - x.max()).mean())


def measures(replies, manners):
    """Patient -> mean manner, turn and observer of its replies."""
    out = defaultdict(list)
    for r in replies:
        own = r["scores"][f"{r['manner']}|{r['side']}"]
        under = [r["scores"][f"{m}|{r['side']}"] for m in manners]
        best = [m for m, x in zip(manners, under, strict=True) if x == max(under)]
        turns = [r["scores"][f"{r['manner']}|{s}"] for s in SIDES]
        out[r["patient"]].append(
            ((own - logmean(under)) / log(2), (own - logmean(turns)) / log(2), (r["manner"] in best) / len(best))
        )
    return {p: dict(zip(("manner", "turn", "observer"), np.mean(v, 0).tolist(), strict=True)) for p, v in out.items()}


def load(policy, kind):
    """The stored measures of a policy, or None if it has not been scored."""
    file = path(policy, kind)
    return measures(read_json(file)["result"], list(KINDS[kind])) if file.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+")
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    p.add_argument("--fraction", type=float, default=0.35)
    args = p.parse_args()
    generator, scorer = Generator(args.fraction), Scorer()
    for policy in args.policies:
        for kind in args.kinds:
            found = measures(compute(policy, kind, generator, scorer), list(KINDS[kind])).values()
            values = {k: round(mean(v[k] for v in found), 3) for k in ("manner", "turn", "observer")}
            print(policy, kind, values, flush=True)


if __name__ == "__main__":
    main()
