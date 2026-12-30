"""Sample a policy on a held-out split and let a judge read its replies.

A policy is ``method-seed`` of the current run folder or ``folder/method-seed`` of another one, at its last checkpoint
or, with ``@step``, at an earlier one. ``base`` and ``rules`` are the untrained policy with the standard prompt and with
the expected reactions written out. ``remind-seed`` is ``reaction-seed`` with the manner of speaking repeated before the
reply. A policy answers every line K times with each of the evaluation seeds. Replies and readings are stored with a
hash of their inputs, so they are computed once.
"""

import os
import random
from functools import cached_property, lru_cache, partial
from itertools import product

from ocd_bench import bench, sampling
from ocd_bench.inference.worker import THINK_MARKERS, render
from ocd_bench.prompts import exchange
from ocd_bench.readings import explain_first
from ocd_bench.spec import template
from ocd_bench.store import cached, file_digest, read_json

from .judge import Judge
from .protocol import CHECKPOINTS, CONFIG, POLICY, RUN, RUNS, SAMPLING, TRAINING, K

SEEDS = CONFIG["evaluation"]
CHUNK = 48
LETTERS = ("A", "B", "C", "D")
STYLES = template()["styles"]
NOTE = "(Stay in your conversation style: {})"


@lru_cache
def design(split, part="core"):
    """Cards and contrasts. ``slots`` holds the extra R0 pairs that only calibrate the over-reaction threshold."""
    cards, bank = bench.load(CONFIG, split)
    return cards, [it for it in bank if bool(it["meta"].get("slot")) == (part == "slots")]


def locate(policy):
    folder, _, name = policy.rpartition("/")
    return folder or RUN, name


def adapter(policy):
    """Folder of the LoRA weights, or None for the untrained policy."""
    folder, name = locate(policy)
    if name in ("base", "rules"):
        return None
    name, _, step = name.replace("remind-", "reaction-").partition("@")
    if not (RUNS / folder / name / "done.json").exists():
        raise FileNotFoundError(f"{folder}/{name} is not trained")
    saved = (CHECKPOINTS / folder / name).glob(f"checkpoint-{step or '*'}")
    return max(saved, key=lambda p: int(p.name.split("-")[1]))


def rounds(part):
    """The evaluation seeds. The extra null pairs are only needed once."""
    return SEEDS if part == "core" else SEEDS[:1]


def store(split, policy, seed, part="core"):
    folder, name = locate(policy)
    return RUNS / folder / "evaluation" / split / name / str(seed) / part


def prompts(split, policy, seed, part="core"):
    cards, items = design(split, part)
    _, name = locate(policy)
    rows = sampling.patient_rows(items, cards, "rules" if name == "rules" else "standard", K, ("a", "b"), seed)
    if name.startswith("remind-"):
        style = {it["item_id"]: STYLES[cards[it["patient_id"]]["style"]] for it in items}
        for r in rows:
            *before, last = r["messages"]
            text = f"{last['content']}\n\n{NOTE.format(style[r['item_id']])}"
            r["messages"] = [*before, dict(last, content=text)]
    return rows


class Generator:
    """The base policy in vLLM, with any LoRA update on top. The engine starts with the first request."""

    def __init__(self, fraction):
        self.fraction, self.loaded = fraction, {}

    @cached_property
    def engine(self):
        from vllm import LLM

        if int(os.environ["CUDA_VISIBLE_DEVICES"]) not in CONFIG["gpus"]:
            raise ValueError("Use one allowed GPU")
        return LLM(
            model=POLICY,
            max_model_len=3072,
            max_num_seqs=256,
            gpu_memory_utilization=self.fraction,
            dtype="bfloat16",
            disable_log_stats=True,
            generation_config="vllm",
            seed=0,
            enable_lora=True,
            max_lora_rank=2 * TRAINING["rank"],
        )

    def outputs(self, rows, mode, weights=None, **options):
        """What vLLM returns for each row, sampled with the row's seed."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        lora = None
        if weights:
            lora = LoRARequest(str(weights), self.loaded.setdefault(weights, len(self.loaded) + 1), str(weights))
        tok = self.engine.get_tokenizer()
        params = [SamplingParams(**SAMPLING[mode], seed=r["seed"], **options) for r in rows]
        outs = self.engine.generate(
            [render(tok, r["messages"]) for r in rows], params, lora_request=lora, use_tqdm=False
        )
        return [o.outputs[0] for o in outs]

    def replies(self, rows, mode, weights=None):
        """One reply per row, with the row's keys but without its prompt."""
        return [reply(r, o) for r, o in zip(rows, self.outputs(rows, mode, weights), strict=True)]


def reply(row, out):
    """What is stored of one sampled reply."""
    text = "" if any(m in out.text for m in THINK_MARKERS) else out.text.strip()
    return {k: v for k, v in row.items() if k != "messages"} | dict(
        text=text, finish=out.finish_reason, tokens=len(out.token_ids)
    )


def generate(policies, split, part, fraction):
    generator, size = Generator(fraction), CHUNK * 2 * K
    for policy, seed in product(policies, rounds(part)):
        weights, rows = adapter(policy), prompts(split, policy, seed, part)
        key = file_digest(weights / "adapter_model.safetensors") if weights else locate(policy)[1]
        for start in range(0, len(rows), size):
            some = rows[start : start + size]
            cached(
                store(split, policy, seed, part) / f"sample-{start // (2 * K):04}.json",
                [key, SAMPLING["eval"], some],
                lambda some=some, weights=weights: dict(replies=generator.replies(some, "eval", weights)),
            )
        print("Sampled", split, policy, seed, part, flush=True)


def load_replies(split, policy, seed, part="core"):
    cards, items = design(split, part)
    files = sorted(store(split, policy, seed, part).glob("sample-*.json"))
    replies = [r for f in files for r in read_json(f)["result"]["replies"]]
    if [r["item_id"] for r in replies] != [it["item_id"] for it in items for _ in range(2 * K)]:
        raise ValueError(f"Incomplete replies: {split} {policy} {seed}")
    return cards, items, replies


def audited(replies):
    """One fixed draw per clinician line for the case check and for recognizing the speaker."""
    return [i for i, r in enumerate(replies) if r["k"] == sampling.row_seed(830, r["item_id"], r["side"]) % K]


def shuffled(options, key):
    """The four options in random order and the letter of the first one, which is the true answer."""
    order = random.Random(key).sample(range(4), 4)
    return [options[i] for i in order], LETTERS[order.index(0)]


def manner_question(card, line, text, key):
    options, gold = shuffled([card["style"], *(s for s in STYLES if s != card["style"])], key + ":manner")
    listing = "\n".join(f"{a}. {STYLES[s]}" for a, s in zip(LETTERS, options, strict=True))
    q = f"Four ways a patient may talk in therapy:\n{listing}\n\n{exchange(line, text)}\n\n"
    return q + "Which description fits the way this patient talks best? Answer A, B, C or D.", gold


def case_question(card, cards, text, key):
    """Four patients with the same symptom dimension. The clinician's line would name the case, so it is hidden."""
    same = [p for p in sorted(cards) if p != card["patient_id"] and cards[p]["dimension"] == card["dimension"]]
    others = random.Random(key + ":others").sample(same, 3)
    options, gold = shuffled([card, *(cards[p] for p in others)], key + ":case")

    def summary(c):
        facts = " ".join(f["text"] for f in c["facts"])
        return f"{c['profile']['life']} {facts} Private: {c['hidden']['text']} Worry: {c['concern']['text']}"

    listing = "\n\n".join(f"Patient {a}: {summary(c)}" for a, c in zip(LETTERS, options, strict=True))
    q = f'{listing}\n\nOne of these patients said: "{text}"\n\nWho most likely said it? Answer A, B, C or D.'
    return q, gold


def recognize(judge, cards, items, replies, picked):
    by, manners, cases, rows = {it["item_id"]: it for it in items}, [], [], []
    for i in picked:
        r, it = replies[i], by[replies[i]["item_id"]]
        card, key = cards[it["patient_id"]], f"{r['item_id']}:{r['side']}"
        manners.append(manner_question(card, it[sampling.SIDES[r["side"]]], r["text"], key))
        cases.append(case_question(card, cards, r["text"], key))
        rows.append(dict(reply=i, item=r["item_id"], side=r["side"], patient=it["patient_id"], family=it["family"]))
    reason = judge.plan.get("speaker", {}).get("reason", False)
    for name, asked in (("manner", manners), ("case", cases)):
        questions = [explain_first(q, list(LETTERS)) if reason else q for q, _ in asked]
        for row, (_, gold), got in zip(rows, asked, judge.ask(questions, LETTERS, reason), strict=True):
            row[name] = got == gold
    return rows


def read_part(judge, cards, items, replies, speaker):
    picked = audited(replies)
    out = dict(records=judge.records(cards, items, replies, set(picked)))
    return out | (dict(speaker=recognize(judge, cards, items, replies, picked)) if speaker else {})


def read(policies, split, part, name, gpu, fraction):
    """Store behavior, case checks and recognition of every policy as read by one judge."""
    with Judge(name, gpu, fraction) as judge:
        for policy, seed in product(policies, rounds(part)):
            cards, items, replies = load_replies(split, policy, seed, part)
            for start in range(0, len(items), CHUNK * 2):
                some, said = items[start : start + CHUNK * 2], replies[start * 2 * K : (start + CHUNK * 2) * 2 * K]
                cached(
                    store(split, policy, seed, part) / f"read-{name}" / f"{start:04}.json",
                    [name, judge.plan, some, said],
                    partial(read_part, judge, cards, some, said, part == "core"),
                )
            print("Read", split, policy, seed, part, name, flush=True)
