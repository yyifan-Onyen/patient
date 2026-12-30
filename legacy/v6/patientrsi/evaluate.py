"""v6 generation and cold test lock. A model checkpoint is identified by name and file hash."""

import os
import shutil
import time
from functools import lru_cache
from pathlib import Path

from ocd_bench import bench, sampling
from ocd_bench.inference.worker import THINK_MARKERS, render
from ocd_bench.spec import NULL, template
from ocd_bench.store import cached, digest, file_digest, read_json, write_json

from .online import CONTINUED, SPEAKER, origin
from .protocol import BASE, CKPT, CONFIG, EVAL, EXP, JUDGES, ROOT, SEEDS, STEPS, K

REFERENCES = ("base", "psi", "rules", *(("q8",) if CONFIG["run"] == "acl21" else ()))
CHUNK = 48
EVAL_SEED = 71103
DEV_PROMPT = "rules+"
DEV_ATTENUATION = "gain28+"


def attenuated_adapter(name):
    """Create a development-only inference copy without changing the saved weights or the training run."""
    if name not in {f"{m}-{s}" for m in ("anchor", "vanilla") for s in SEEDS}:
        raise ValueError("A final matched adapter is required")
    source = location(name)
    dest = ROOT / "gains" / name
    config = read_json(source / "adapter_config.json")
    assert config["lora_alpha"] == 32 and config["r"] == 16 and not config["alpha_pattern"]
    dest.mkdir(parents=True, exist_ok=True)
    path_config = dest / "adapter_config.json"
    modified = dict(config, lora_alpha=28)
    if not path_config.exists():
        write_json(path_config, modified)
    if read_json(path_config) != modified:
        raise ValueError("Unexpected inference scale")
    weights = dest / "adapter_model.safetensors"
    if not weights.exists():
        with (source / weights.name).open("rb") as src, weights.open("xb") as out:
            shutil.copyfileobj(src, out)
    if file_digest(weights) != file_digest(source / weights.name):
        raise ValueError("Expected an unchanged final adapter")
    return dest


def location(name):
    if name in REFERENCES:
        return None
    if name.startswith(DEV_ATTENUATION):
        return attenuated_adapter(name.removeprefix(DEV_ATTENUATION))
    if name.startswith(DEV_PROMPT):
        name = name.removeprefix(DEV_PROMPT)
        if name not in {f"{m}-{s}" for m in ("paired", "anchor", "vanilla") for s in SEEDS}:
            raise ValueError("Use a final matched GRPO adapter for the rule-prompt experiment")
    model, sep, n = name.partition("@")
    step = int(n) if sep else STEPS
    if not all(c.isalnum() or c in "-_" for c in model) or step not in range(25, STEPS + 1, 25):
        raise ValueError(name)
    if step == STEPS and not (ROOT / model / "done.json").exists():
        raise FileNotFoundError(model)
    folder = CKPT / model / f"checkpoint-{step}"
    if not (folder / "trainer_state.json").is_file():
        raise FileNotFoundError(folder)
    return folder


def identity(name):
    folder = location(name)
    if name.startswith(DEV_ATTENUATION):
        return digest([file_digest(folder / "adapter_model.safetensors"), read_json(folder / "adapter_config.json")])
    return file_digest(folder / "adapter_model.safetensors") if folder else name


def training_spec(name):
    record = read_json(ROOT / name / "spec.json")["result"]
    if f"{record['method']}-{record['seed']}" != name or record["steps"] != STEPS:
        raise ValueError(f"Unexpected training recipe for {name}")
    if record["seed"] not in SEEDS:
        raise ValueError(name)
    return record


def planned_spec(name):
    """The recorded recipe, or the one the configuration implies for a run that has not started."""
    if (ROOT / name / "spec.json").exists() or CONFIG["run"] == "acl21":
        return training_spec(name)
    method, seed = name.rsplit("-", 1)
    for s in SEEDS:
        if (ROOT / f"{method}-{s}" / "spec.json").exists():
            return training_spec(f"{method}-{s}") | dict(seed=int(seed)) | origin(method, seed)
    micro = 2 if method in (*SPEAKER, *CONTINUED) else EXP["micro"].get(method, EXP["micro"]["online"])
    base = dict(method=method, seed=int(seed), steps=STEPS, config=CONFIG["_hash"], micro=micro, checkpointing=False)
    return base | origin(method, seed)


def implementation():
    files = (
        "protocol.py",
        "online.py",
        "train.py",
        "judge.py",
        "faith.py",
        "evaluate.py",
        "readout.py",
        *(() if CONFIG["run"] == "acl21" else ("speaker.py", "traits.py")),
    )
    return {n: file_digest(Path(__file__).with_name(n)) for n in files}


def freeze(method, baselines=("sft", "dpo", "vanilla"), seeds=None):
    """Lock all recipes before any test generation, including in-flight replications.

    In-flight replications must already have a training manifest. Only the last
    checkpoint can be sealed. A new seed, checkpoint, recipe or reward cannot
    enter the comparison once the lock exists.
    """
    names = [*REFERENCES, *(f"{m}-{s}" for m in (*baselines, method) for s in seeds or SEEDS)]
    selection = read_json(ROOT / "selection.json")
    if selection["method"] != method or not selection["dev_evidence"]:
        raise ValueError("Missing development decision")
    specs = {n: planned_spec(n) for n in names if n not in REFERENCES}
    settings = dict(
        specs=specs, step=STEPS, eval=EVAL, k=K, seed=EVAL_SEED, config=CONFIG["_hash"], code=implementation()
    )

    def commit():
        models = {n: identity(n) if n in REFERENCES or (ROOT / n / "done.json").exists() else None for n in names}
        return dict(models=models, settings=settings, selection=selection, time=time.time())

    return cached(ROOT / "freeze.json", [names, settings, selection], commit)


def seal(lock, name, key):
    settings = lock["settings"]
    spec = settings["specs"][name]
    if spec != training_spec(name):
        raise ValueError("Changed training manifest")
    done = read_json(ROOT / name / "done.json")
    if any(done[k] != v for k, v in spec.items()) or done["replies"] != STEPS * EXP["responses"]:
        raise ValueError("Incomplete frozen policy")
    return cached(
        ROOT / "sealed" / (name + ".json"),
        [digest(lock), key],
        lambda: dict(model=key, name=name, time=time.time()),
    )


def check_policy(split, name):
    if split not in ("test", "dev"):
        raise ValueError(split)
    if name.startswith((DEV_PROMPT, DEV_ATTENUATION)) and split != "dev":
        raise ValueError("Supplementary GRPO interventions are development-only")
    key = identity(name)
    if split == "test":
        lock = read_json(ROOT / "freeze.json")["result"]
        if "settings" in lock:
            settings = lock["settings"]
            if settings["config"] != CONFIG["_hash"] or settings["code"] != implementation():
                raise ValueError("Evaluation differs from the locked protocol")
        if name in lock["models"] and lock["models"][name] is None:
            seal(lock, name, key)
        elif lock["models"].get(name) != key:
            raise ValueError("Test evaluation requires an exact frozen policy")
    return key


@lru_cache(maxsize=4)
def load_split(split):
    if split not in ("dev", "test"):
        raise ValueError(split)
    return bench.load(CONFIG, split)


def design(split, part):
    cards, bank = load_split(split)
    if part == "core":
        return cards, [it for it in bank if not it["meta"].get("slot")]
    if part == "slots":
        return cards, [it for it in bank if it["meta"].get("slot")]
    if part == "persona":
        out, items = {}, []
        for it in bank:
            if it["family"] == NULL or it["patient_id"] not in sorted(cards)[:24]:
                continue
            pid = it["patient_id"]
            for style in template()["styles"]:
                key = pid + "_" + style
                out[key] = dict(cards[pid], style=style, patient_id=key)
                items.append(dict(it, patient_id=key, item_id=it["item_id"] + "_" + style))
        return out, items
    raise ValueError(part)


def prompts(cards, items, name, part):
    variant = name if name in ("rules", "psi") else "standard"
    if name.startswith(DEV_PROMPT):
        variant = "rules"
    rows = sampling.patient_rows(items, cards, variant, K, ("a", "b"), EVAL_SEED)
    if part == "persona":
        for row in rows:
            row["seed"] = sampling.row_seed(EVAL_SEED, row["item_id"].split("_")[0], row["side"], row["k"])
    return rows


class Generator:
    """Reuse the same vLLM base engine across all compatible LoRA runs."""

    def __init__(self, fraction, q8=False):
        from transformers import AutoTokenizer
        from vllm import LLM

        if os.environ["CUDA_VISIBLE_DEVICES"] not in [str(g) for g in CONFIG["gpus"]]:
            raise ValueError("One authorized GPU is required")
        self.q8 = q8
        self.model = JUDGES["judge"] if q8 else BASE
        self.tok = AutoTokenizer.from_pretrained(self.model)
        self.engine = LLM(
            model=self.model,
            max_model_len=3072,
            max_num_seqs=256,
            gpu_memory_utilization=fraction,
            dtype="bfloat16",
            disable_log_stats=True,
            generation_config="vllm",
            seed=0,
            enable_lora=not q8,
            max_lora_rank=EXP["rank"],
        )
        self.ids = {}

    def generate(self, rows, name):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        if (name == "q8") != self.q8:
            raise ValueError(name)
        folder = location(name)
        lora = LoRARequest(name, self.ids.setdefault(name, len(self.ids) + 1), str(folder)) if folder else None
        inputs = [render(self.tok, r["messages"]) for r in rows[::K]]
        params = [SamplingParams(**EVAL, seed=r["seed"]) for r in rows]
        generated = self.engine.generate(
            [x for x in inputs for _ in range(K)], params, lora_request=lora, use_tqdm=False
        )
        return [
            dict(
                text=out.outputs[0].text.strip(),
                finish=out.outputs[0].finish_reason,
                tokens=len(out.outputs[0].token_ids),
                prompt_tokens=len(out.prompt_token_ids),
            )
            for out in generated
        ]


def path(split, name, part):
    return ROOT / "evaluation" / split / name / part


def generate(engine, split, name, part):
    key = check_policy(split, name)
    cards, bank = design(split, part)
    folder = path(split, name, part)
    durations = []
    for start in range(0, len(bank), CHUNK):
        items = bank[start : start + CHUNK]
        rows = prompts(cards, items, name, part)

        def compute(rows=rows):
            t = time.monotonic()
            outs = engine.generate(rows, name)
            replies = []
            for r, o in zip(rows, outs, strict=True):
                if any(m in o["text"] for m in THINK_MARKERS):
                    o = dict(o, text="")
                replies.append({k: r[k] for k in ("item_id", "side", "k", "seed")} | o)
            return dict(replies=replies, duration=time.monotonic() - t)

        data = cached(folder / f"sample-{start:04}.json", [key, EVAL, rows], compute)
        durations.append(data["duration"])
        print(split, name, part, start, round(data["duration"], 2), flush=True)
    write_json(folder / "generated.json", dict(model=key, n=len(bank) * 2 * K, seconds=sum(durations), seed=EVAL_SEED))


def sample_many(names, split, parts, fraction):
    q8 = names[0] == "q8"
    for name in names:
        check_policy(split, name)
    engine = Generator(fraction, q8)
    for name in names:
        for part in parts:
            generate(engine, split, name, part)
