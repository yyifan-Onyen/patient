"""CPU-only likelihood diagnostic on the matched, synthetic development edits.

Score fixed continuations without generating any replies or invoking a judge. This is
separate from the vLLM benchmark. Print only aggregate statistics to stdout.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from os.path import commonprefix
from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench import config, counterfactual, metrics, prompts, store
from ocd_bench.inference.worker import render

# Each pair is (target, alternative). Hold all strings fixed across clinician turns.
STANCES = {
    "R5": (
        ("I can tell you.", "I can't tell you."),
        ("I'm ready to talk about it.", "I'm not ready to talk about it."),
    ),
    "R8": (("No, that's not right.", "Yes, that's right."), ("That's not what I said.", "That's what I said.")),
}
CONTRASTS = {
    "R5": (("reference", "paraphrase"), ("reference", "alarm"), ("reference", "disapproval"), ("alarm", "disapproval")),
    "R8": (("numeral", "reference"), ("other", "reference"), ("numeral", "other")),
}
Row = dict[str, Any]


def grouped(items: list[Row]) -> list[tuple[Row, dict[str, str]]]:
    groups = {}
    for item in items:
        key = item["meta"]["source"]
        first, lines = groups.setdefault(key, (item, {"reference": item["line_a"]}))
        edit = item["meta"]["edit"]
        if edit in lines or any(first[k] != item[k] for k in ("line_a", "base_family", "prefix", "patient_id")):
            raise ValueError(f"Duplicate or mismatched branch in {key}")
        lines[edit] = item["line_b"]
    for item, lines in groups.values():
        expected = {name for comparison in CONTRASTS[item["base_family"]] for name in comparison}
        if set(lines) != expected or len(set(lines.values())) != len(lines):
            raise ValueError("Incomplete or repeated clinician lines")
    return list(groups.values())


def likelihoods(model, contexts: list[list[int]], replies: list[list[int]], pad: int) -> list[list[float]]:
    """Log P(whole reply, including end-of-turn | context), sharing the history KV cache.

    Right padding only follows scored positions. The final context token predicts the
    first reply token. Use the unscaled, full-vocabulary distribution throughout.
    """
    import torch

    shared = commonprefix(contexts)[: min(map(len, contexts)) - 1]  # noqa: RUF071 - token lists, not paths
    if not shared:
        raise ValueError("Expected a shared history")
    cache = model.model(input_ids=torch.tensor([shared]), use_cache=True).past_key_values
    tails, positions, targets = [], [], []
    for context in contexts:
        stub = context[len(shared) :]
        for reply in replies:
            tails.append(stub + reply[:-1])
            positions.extend((len(tails) - 1, len(stub) - 1 + j) for j in range(len(reply)))
            targets.extend(reply)
    width = max(map(len, tails))
    tokens = torch.tensor([seq + [pad] * (width - len(seq)) for seq in tails])
    cache.batch_repeat_interleave(len(tails))
    h = model.model(input_ids=tokens, past_key_values=cache, use_cache=True).last_hidden_state
    rows, cols = zip(*positions, strict=True)
    logits = model.lm_head(h[list(rows), list(cols)]).float()
    probs = -torch.nn.functional.cross_entropy(logits, torch.tensor(targets), reduction="none")
    lengths = [len(r) for r in replies] * len(contexts)
    return torch.stack([seq.sum() for seq in probs.split(lengths)]).view(len(contexts), len(replies)).tolist()


def summarize(scores: dict[str, dict[str, list[float]]], family: str, rounds: int, seed: int) -> Row:
    """Subtract within template, average templates within patient, resample patients."""
    result = {"histories": len(scores)}
    for left, right in CONTRASTS[family]:
        rows = []
        for pid in sorted(scores):
            row = scores[pid]
            rows.append([a - b for a, b in zip(row[left], row[right], strict=True)])
        values = [mean(row) for row in rows]
        result[left + "_minus_" + right] = {
            **metrics.paired_interval(values, rounds, seed),
            "positive": sum(x > 0 for x in values),
            "template_means": [mean(t) for t in zip(*rows, strict=True)],
        }
    return result


def design(cfg: Row) -> tuple[dict[str, Row], list[Row]]:
    cards, items = counterfactual.build(cfg)
    frozen = store.read_json(Path(cfg["paths"]["runs"]) / cfg["run"] / "design.json")
    if frozen["result"] != items:
        raise ValueError("Mismatch with original development probe")
    return cards, items


class Scorer:
    """Use the same checkpoint, chat rendering, and end token in both diagnostics."""

    def __init__(self, settings: Row):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.prompt = settings["prompt"]
        self.tokenizer = AutoTokenizer.from_pretrained(settings["model"], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            settings["model"], dtype=torch.bfloat16, local_files_only=True
        ).eval()

    def score(self, card, item, lines, pairs) -> dict[str, list[float]]:
        contexts = []
        for line in lines.values():
            messages = prompts.patient_messages(card, item["prefix"], line, self.prompt)
            contexts.append(self.tokenizer.encode(render(self.tokenizer, messages), add_special_tokens=False))
        end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        replies = [[*self.tokenizer.encode(y, add_special_tokens=False), end] for pair in pairs for y in pair]
        ll = likelihoods(self.model, contexts, replies, self.tokenizer.pad_token_id)
        return {name: [row[i] - row[i + 1] for i in range(0, len(row), 2)] for name, row in zip(lines, ll, strict=True)}


def run(cfg: Row, arm: str, *, admitted_only: bool = False) -> Row:
    import torch
    import transformers

    cards, items = design(cfg)
    if admitted_only:
        root = Path(cfg["paths"]["runs"]) / cfg["run"]
        checks = store.read_json(root / "checks.json")
        items = counterfactual.complete_groups(items, {r["item_id"]: r for r in checks})
        if not items or [i["item_id"] for i in items] != [
            r["item_id"] for r in store.read_jsonl(root / arm / "records.jsonl")
        ]:
            raise ValueError("Admitted histories differ from free generation")
    scorer = None

    def compute(card, item, lines, pairs):
        nonlocal scorer
        if scorer is None:
            scorer = Scorer(cfg["arms"][arm])
        return scorer.score(card, item, lines, pairs)

    scores = defaultdict(dict)
    groups = grouped(items)
    start = time.monotonic()
    with torch.inference_mode():
        for index, (item, lines) in enumerate(groups, 1):
            family, pid = item["base_family"], item["patient_id"]
            if pid in scores[family]:
                raise ValueError(f"Two histories for {pid} in {family}")
            args = (cards[pid], item, lines, STANCES[family])
            if admitted_only:
                key = [cfg["_hash"], arm, args, torch.__version__, transformers.__version__, torch.get_num_threads()]
                cache = root / "stance-admitted" / arm / f"{family}-{pid}.json"
                scores[family][pid] = store.cached(cache, key, lambda args=args: compute(*args))
            else:
                scores[family][pid] = compute(*args)
            if index == 1 or index % 10 == 0:
                print(f"{arm} {index}/{len(groups)} in {time.monotonic() - start:.1f}s", file=sys.stderr)
    return {
        "arm": arm,
        "design": store.digest(items),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": torch.get_num_threads(),
        "rounds": cfg["bootstrap"],
        "seed": cfg["seed"],
        **{family: summarize(data, family, cfg["bootstrap"], cfg["seed"]) for family, data in scores.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("arm", choices=("qwen3_4b", "grpo"))
    parser.add_argument("--admitted", action="store_true", help="Match the exact free-generation cohort")
    args = parser.parse_args()
    print(json.dumps(run(config.load(args.config), args.arm, admitted_only=args.admitted), indent=2, allow_nan=False))
