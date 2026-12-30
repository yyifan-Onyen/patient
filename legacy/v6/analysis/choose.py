"""Must a patient that reacts well sound like all others? Keep the replies of the untrained patient that already do.

For each reply the untrained patient draws up to ``TRIES`` times, and the training reader keeps the first draw that
agrees with the case and shows the intended reaction, which is a full reward of Vanilla GRPO. No weight changes. With
many tries this is the untrained policy given a full reward, so the reward itself asks for nothing more. The reader is
told which version of the clinician line it sees. A real session has no such label, so this is a proof that reaction
and voice can go together, and not a method.

    PATIENT_CONFIG=four.yaml $OCD_PY -m analysis.choose make
    PATIENT_CONFIG=four.yaml CUDA_VISIBLE_DEVICES=6 $OCD_PY -m analysis.choose generate --fraction 0.2
"""

import argparse
from collections import Counter

from ocd_bench import readings, sampling
from ocd_bench.spec import NULL
from ocd_bench.store import write_json
from patientrsi import evaluate
from patientrsi.judge import annotate
from patientrsi.online import target
from patientrsi.protocol import CONFIG, EVAL, ROOT, SEEDS, pool

from . import unseen
from .cross import EIGHT, FOUR
from .remind import make

TRIES, PART = 8, 256
NAME = f"choose-{SEEDS[0]}"


def grade(items, cards, replies, workers):
    """The reward of Vanilla GRPO for each reply on its own."""
    by, answers = {it["item_id"]: it for it in items}, annotate(cards, items, replies, workers=workers)
    out = []
    for i, r in enumerate(replies):
        item, got = by[r["item_id"]], answers.get(i)
        good = readings.valid(r) and readings.faithful(got)
        out.append(float(target(item, r["side"], readings.metric(item, got))) if good else 0.0)
    return out


def choose(rows, draw, score, tries=TRIES):
    """The first full reward among ``tries`` draws of each row, or the best draw if there is none. The first draw has
    the seed of the untrained patient, so rows without a target (``score`` is None) keep its replies."""
    best, reward, used = [None] * len(rows), [-1.0] * len(rows), [0] * len(rows)
    todo = list(range(len(rows)))
    for t in range(tries):
        if not todo:
            break
        part = [rows[i] if t == 0 else dict(rows[i], seed=later(rows[i], t)) for i in todo]
        outs = draw(part)
        for i, o, s in zip(todo, outs, score(part, outs), strict=True):
            used[i] += 1
            if s is None or s > reward[i]:
                best[i], reward[i] = o, 1.0 if s is None else s
        todo = [i for i in todo if reward[i] < 1]
    return [dict(o, reward=r, tries=n) for o, r, n in zip(best, reward, used, strict=True)]


def later(row, t):
    return sampling.row_seed(row["seed"], row["item_id"], row["side"], 1000 * t + row["k"])


class Chosen:
    """Takes the place of the engine in ``evaluate.generate`` and ``unseen.sample``."""

    def __init__(self, fraction):
        self.made, self.workers = evaluate.Generator(fraction), pool()
        self.cards, self.items = {}, {}
        for part in ("core", "persona"):
            cards, bank = evaluate.design("dev", part)
            self.cards |= cards
            self.items |= {it["item_id"]: it for it in bank}
        self.used = Counter()

    def draw(self, rows):
        from vllm import SamplingParams

        prompts = [evaluate.render(self.made.tok, r["messages"]) for r in rows]
        params = [SamplingParams(**EVAL, seed=r["seed"]) for r in rows]
        return [
            dict(
                text=o.outputs[0].text.strip(),
                finish=o.outputs[0].finish_reason,
                tokens=len(o.outputs[0].token_ids),
                prompt_tokens=len(o.prompt_token_ids),
            )
            for o in self.made.engine.generate(prompts, params, use_tqdm=False)
        ]

    def score(self, rows, outs):
        ask = [i for i, r in enumerate(rows) if self.items[r["item_id"]]["family"] != NULL]
        replies = [{k: rows[i][k] for k in ("item_id", "side", "k")} | outs[i] for i in ask]
        items = [self.items[x] for x in dict.fromkeys(r["item_id"] for r in replies)]
        got = dict(zip(ask, grade(items, self.cards, replies, self.workers), strict=True)) if ask else {}
        return [got.get(i) for i in range(len(rows))]

    def generate(self, rows, name):
        """In small parts, since a training run may ask the same reader and would wait for a large one."""
        if len(rows) > PART:
            return [o for i in range(0, len(rows), PART) for o in self.generate(rows[i : i + PART], name)]
        out = choose(rows, self.draw, self.score)
        for r, o in zip(rows, out, strict=True):
            if self.items[r["item_id"]]["family"] != NULL:
                self.used[o["tries"] if o["reward"] == 1 else "none"] += 1
        print("draws until a full reward", sorted(self.used.items(), key=str), flush=True)
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("make", "generate"))
    p.add_argument("--fraction", type=float, default=0.2)
    args = p.parse_args()
    if CONFIG["run"] not in (FOUR, EIGHT):
        raise SystemExit("Set PATIENT_CONFIG to four.yaml or eight.yaml")
    if args.stage == "make":
        return make(NAME, zero=True, tries=TRIES)
    engine = Chosen(args.fraction)
    evaluate.generate(engine, "dev", NAME, "core")
    core, engine.used = dict(engine.used), Counter()
    cards, bank = evaluate.design("dev", "persona")
    rows = unseen.swap(evaluate.prompts(cards, bank, "base", "persona"))
    texts = unseen.sample(lambda: engine, NAME, rows)
    replies = [unseen.reply(r, r["manner"], t) for r, t in zip(rows, texts, strict=True)]
    write_json(ROOT / NAME / "tries.json", dict(core=core, new=dict(engine.used)))
    engine.made = None  # frees the GPU while the classifier runs
    found = unseen.recognize_all([(replies, list(unseen.NEW))])[0]
    print(NAME, "new manners", round(100 * sum(found.values()) / len(found), 1), flush=True)
    write_json(ROOT / "unseen" / f"remind-{NAME}-accuracy.json", found)


if __name__ == "__main__":
    main()
