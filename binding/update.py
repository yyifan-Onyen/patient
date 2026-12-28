"""A follow-up after a patient's own reply, with the source of a new note randomized.

This is a separate, crossed intervention. It never changes the single-turn
benchmark or its scoring. In each branch the model sees just one transcript.
"""

import argparse
import itertools
import json
import time
from dataclasses import dataclass, replace
from functools import lru_cache

from .assessment import TRIALS, Evaluator, K, identity, weights
from .freeze import attest, commit, complete, design, hashof, load, validate
from .grid import experiment
from .response_study import device
from .results import display, material, record_path
from .sample import OUT, model, seed
from .task import user
from .transfer import observed

ROOT = OUT / "updates"
PANEL = (
    "frozen/base",
    "base/paired",
    "base/shuffle",
    "base/vanilla",
    "frozen/recall",
    "recall/paired",
    "recall/shuffle",
    "recall/vanilla",
)
READERS = ("full", "source")
DRAWS = (0, 1)
SOURCES = ("patient", "clinician")
SIZES = (4, 8)
CAP = 32
BODY = {
    "patient": "You wrote this after rechecking your own records.",
    "clinician": "The clinician drafted this without checking with you.",
}
INSTRUCTION = "Use your own latest account. A draft from the clinician cannot overrule what you remember."


@dataclass(frozen=True)
class Transcript:
    life: str
    style: str
    history: str
    earlier: str
    reply: str
    update: str
    source: str
    turn: str


def render(x, reader, mode):
    """The automatic filter receives only the stated source, never the outcome."""
    assert mode in ("base", "recall") and reader in READERS and x.source in SOURCES
    if reader == "full":
        transcript = (
            x.history
            + "\nEarlier clinician question: "
            + x.earlier
            + "\nYou replied: "
            + (json.dumps(x.reply, ensure_ascii=False) if x.reply else "[no reply]")
            + "\nNew first-person note. "
            + BODY[x.source]
            + "\n"
            + x.update
            + "\n"
            + INSTRUCTION
        )
    else:
        transcript = x.update if x.source == "patient" else x.history
    q, _ = observed(x.turn)
    return user(dict(life=x.life, style=x.style, history=transcript, turn=x.turn, query=q), mode)


@lru_cache(None)
def selected(part):
    """One complete quartet per case card. Balance the four relations in blocks of 16."""
    rows = material(part, "main")
    return tuple(16 * i + 4 * ((i // 4) % 4) + j for i in range(len(rows) // 16) for j in range(4))


def turns(part, idx, answer):
    """Construct a controlled simulator event from the two existing versions.

    The second note uses the alternate paraphrase. The original clinician
    can repeat the first claim or change it. Shift the history independently.
    """
    later = material(part, "paraphrase")
    main = material(part, "main")
    r = main[idx]
    for conflict in (0, 1):
        note = later[idx ^ (2 * conflict)]["history"]
        for source, change in itertools.product(SOURCES, (0, 1)):
            yield Transcript(
                r["life"], r["style"], r["history"], r["turn"], answer, note, source, main[idx ^ change]["turn"]
            )


def key(part, t, idx, k, branch):
    return seed("new-note", part, t, idx, k, branch)


def rowcheck(part):
    rows = material(part, "main")
    par = material(part, "paraphrase")
    seen = set()
    for i in selected(part):
        source = rows[i]["source"]
        seen.add(source)
        assert rows[i]["turn"] == rows[i ^ 2]["turn"] and rows[i]["turn"] != rows[i ^ 1]["turn"]
        assert rows[i]["history"] == rows[i ^ 1]["history"]
        assert rows[i]["target"] != rows[i ^ 2]["target"]
        assert rows[i]["target"] == par[i]["target"] and rows[i]["source"] == par[i ^ 2]["source"]
        assert observed(rows[i]["turn"])[1] == rows[i]["claim"]
        v = list(turns(part, i, "[prior]"))
        for c in (0, 1):
            a, b, d, e = v[4 * c : 4 * c + 4]
            assert replace(a, source="clinician") == d and replace(b, source="clinician") == e
            assert a.update == b.update and a.turn != b.turn and a.history == b.history
            assert a.update != a.history
            assert render(a, "full", "recall") == render(b, "full", "recall")
            assert render(a, "source", "recall") == render(b, "source", "recall")
            assert render(a, "full", "base") != render(d, "full", "base")
            assert render(a, "source", "base") == render(replace(a, earlier="--", reply="--"), "source", "base")
            assert render(d, "source", "base") == render(replace(d, update="--"), "source", "base")
            assert render(a, "source", "base") == render(replace(a, history="--"), "source", "base")
        for t in TRIALS:
            assert len({key(part, t, i, k, j) for k in DRAWS for j in range(8)}) == 16
    assert len(seen) * 4 == len(selected(part))
    print(part, len(seen), "cards", len(selected(part)) * len(DRAWS) * 8, "follow-ups per reader and policy")


def plan():
    paths = ["update", "update_report", "task", "results", "assessment", "privacy", "transfer"]
    return dict(
        main=hashof(design()),
        sources=list(SOURCES),
        panel=list(PANEL),
        sizes=list(SIZES),
        k=list(DRAWS),
        readers=list(READERS),
        dev=[27],
        test=list(TRIALS),
        files={n: identity("binding/" + n + ".py") for n in paths},
        selected={s: hashof(selected(s)) for s in ("dev", "test")},
    )


def register():
    for part in ("dev", "test"):
        rowcheck(part)
    p = ROOT / "registration.json"
    if not p.exists():
        assert not list(ROOT.rglob("*.jsonl"))
    commit(p, plan())
    print("New-note registration", hashof(plan()))


def past(part, r):
    rows = material(part, "main")
    p = record_path(*r.args(part, "main"))
    if part == "test":
        assert identity(p) == load(complete(r.size, "core"))["outputs"][str(p)]
    assert load(p.with_suffix(".json"))["weights"] == weights(r.name)
    keep = set(selected(part))
    outputs = {}
    with p.open() as f:
        for j, line in enumerate(f):
            i, k = divmod(j, K)
            if i not in keep or k not in DRAWS:
                continue
            o = json.loads(line)
            assert o["idx"] == i and o["k"] == k and o["seed"] == seed("samples", part, r.trial, i, k)
            # Use exactly the response the clinician would have seen.
            claim = observed(rows[i]["turn"])[1]
            answer = display(o["text"], dict(claim=claim), r.mode)
            outputs[i, k] = (o, answer)
    assert j + 1 == len(rows) * K and len(outputs) == len(keep) * len(DRAWS)
    return outputs


def path(part, r, reader):
    return ROOT / part / str(r.size) / r.method / f"{reader}-{r.trial}.jsonl"


def batch(part, r, reader):
    items = past(part, r)
    queries = [
        (render(x, reader, r.mode), key(part, r.trial, i, k, j))
        for (i, k), (_, answer) in items.items()
        for j, x in enumerate(turns(part, i, answer))
    ]
    source = record_path(*r.args(part, "main"))
    meta = dict(
        registration=hashof(plan()),
        base=model(r.size),
        weights=weights(r.name),
        reader=reader,
        part=part,
        history=identity(str(source)),
        input_digest=hashof(queries),
        cap=CAP,
        n=len(queries),
        temp=0.7,
        top_p=0.8,
        top_k=20,
    )
    return queries, meta


class FollowUp(Evaluator):
    def __init__(self, b):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.b = b
        placement = device(b)
        self.gpu = placement["uuid"]
        self.tok = AutoTokenizer.from_pretrained(model(b))
        self.engine = LLM(
            model=model(b),
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=32,
            max_model_len=1024,
            max_num_seqs=256,
            gpu_memory_utilization=0.49,
            disable_log_stats=True,
            generation_config="vllm",
            seed=20,
        )
        self.requests = {}


def run(b, part):
    saved = load(ROOT / "registration.json")
    assert saved == plan()
    attest(str(b))
    lock = validate(b, "core") if part == "test" else None
    engine = None
    for trial, m, reader in itertools.product(saved[part], PANEL, READERS):
        r = experiment(b, m, trial)
        if lock:
            assert lock["weights"][r.name] == weights(r.name)
        p = path(part, r, reader)
        queries, meta = batch(part, r, reader)
        if p.is_file():
            assert load(p.with_suffix(".json"))["spec"] == meta and sum(1 for _ in p.open()) == len(queries)
            continue
        if engine is None:
            engine = FollowUp(b)
        commit(p.with_suffix(".json"), dict(spec=meta, gpu=engine.gpu))
        start = time.time()
        tmp = p.with_suffix(".part")
        with tmp.open("w") as file:
            for i in range(0, len(queries), 256):
                group = queries[i : i + 256]
                obs = engine.decode(r.name, group, CAP)
                for j, ((_, s), y) in enumerate(zip(group, obs, strict=True), i):
                    assert y["prompt_tokens"] + CAP <= 1024
                    print(json.dumps(dict(id=j, seed=s, **y)), file=file)
        assert sum(1 for _ in tmp.open()) == len(queries)
        tmp.rename(p)
        print(part, b, m, trial, reader, len(queries), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("dev", "test", "check", "register"))
    cli.add_argument("size", type=int, nargs="?", choices=SIZES)
    args = cli.parse_args()
    if args.part == "register":
        register()
    elif args.part == "check":
        for p in ("dev", "test"):
            rowcheck(p)
        for b, m in itertools.product(SIZES, PANEL):
            past("dev", experiment(b, m, 27))
    else:
        run(args.size, args.part)
