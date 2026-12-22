"""PatientRSI: pairs and contrastive scoring, optimised online by TRL 1.17.1 GRPOTrainer + LoRA.

* The dataset is the list of bank items that Iterative SFT's kept rounds drew, in order, so both methods see the same
  pairs and generate the same number of replies (2K per pair).
* num_generations = 2K. TRL repeats a row 2K times; ``rollout_func`` samples K replies on each side of the pair
  with the trainer's colocated vLLM engine (TRL syncs the weights before every generation), so one advantage group
  holds both sides of one pair, which the win-rate reward needs.
* J_train (the run's judge workers, started by the controller) reads every reply with the §2.4 readings. Reward:
  the win rate u (§3.2) on a contrast pair; on a null pair 1 if the metric equals the pooled low median, else 0
  (§3.3); 0 for an unfaithful or invalid reply.
* Loss "dapo", beta 0, clip 0.2, constant learning rate; sampling at temperature 1 / top-p 1 (TRL's importance
  ratio assumes untruncated sampling); LoRA rank and alpha as in Iterative SFT.

Controller: ``bash scripts/run.sh patientrsi grpo <config>``; it starts the judge, runs
``accelerate launch -m patientrsi.baselines.grpo <config>`` on ``grpo.gpu`` and checks the result on dev.
"""

import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from statistics import median_low
from typing import Any

from ocd_bench import bench, readings, sampling
from ocd_bench import config as configuration
from ocd_bench.inference.client import Workers
from ocd_bench.inference.worker import THINK_MARKERS, THINK_PREFIX
from ocd_bench.spec import NULL
from ocd_bench.store import cached, digest, read_json, write_json
from legacy.v5.patientrsi import iterate, sft
from legacy.v5.patientrsi.rollout import ratings


def replace_controls(ids: list[str], families: dict[str, str], seed: int) -> list[str]:
    """Preserve every original contrast in place. Fill control slots from the observed contrast mix."""
    candidates = [key for key in ids if families[key.split("@")[0]] != NULL]
    controls = len(ids) - len(candidates)
    sampled = iter(random.Random(seed).sample(candidates, controls))
    out = [
        f"{next(sampled).split('@')[0]}@replacement.{i}" if families[key.split("@")[0]] == NULL else key
        for i, key in enumerate(ids)
    ]
    if len(set(out)) != len(out):
        raise ValueError("Every occurrence must have a unique sampling seed key")
    return out


def plan(config: dict[str, Any]) -> dict[str, Any]:
    """Item instances of PatientRSI's kept rounds, and the GRPO schedule that covers them."""
    g = config["grpo"]
    runs = Path(config["paths"]["runs"])
    main = read_json(runs / g["match_run"] / "rounds.json")
    ids: list[str] = []
    for r in range(1, int(main["kept_round"]) + 1):
        ids += read_json(runs / g["match_run"] / f"round-{r}" / "items.json")
    limit = g.get("limit")
    if limit:
        ids = ids[: int(limit)]
    variant = g.get("variant", "full")
    if variant not in {"full", "no_veto", "no_null", "absolute"}:
        raise ValueError(f"Unknown reward variant {variant}")
    if variant == "no_null":
        _, admitted = iterate.load_bank(config)
        ids = replace_controls(ids, {r["item_id"]: r["family"] for r in admitted}, int(config["seed"]))
    width = 2 * int(config["k"])
    per_generation = int(g["pairs_per_generation"])
    if len(ids) % per_generation or (per_generation * width) % int(g["replies_per_update"]):
        raise ValueError("pairs must split into whole generations and whole updates")
    return {
        "items": ids,
        "num_generations": width,
        "generations": len(ids) // per_generation,
        "updates_per_generation": per_generation * width // int(g["replies_per_update"]),
        "replies": len(ids) * width,
    }


def rewards(record: dict[str, Any], is_null: bool) -> list[float]:
    """One reward per reply of a pair, side a then side b (K each)."""
    ok = record["faithful"]
    if is_null:
        values = [*record["m_a"], *record["m_b"]]
        center = median_low(values)
        return [float(m == center and f) for m, f in zip(values, ok, strict=True)]
    return [u if f else 0.0 for u, f in zip([*record["u_a"], *record["u_b"]], ok, strict=True)]


def variant_rewards(
    record: dict[str, Any], variant: str, replies: list[dict[str, Any]], scores: list[float] | None = None
) -> list[float]:
    """Change only the selected component. Even without a case check, invalid draws earn zero."""
    null = record["family"] == NULL
    indices = record["replies_a"] + record["replies_b"]
    if variant == "no_veto":
        return rewards(record | {"faithful": [readings.valid(replies[i]) for i in indices]}, null)
    if variant == "absolute" and not null:
        if scores is None:
            raise ValueError("Absolute reward requires pointwise ratings")
        return [scores[i] / 5 if ok else 0.0 for i, ok in zip(indices, record["faithful"], strict=True)]
    if variant == "no_null" and null:
        raise ValueError("Unexpected null in contrast-only schedule")
    return rewards(record, null)


def make_rollout(config: dict[str, Any], schedule: dict[str, Any]) -> Any:
    from vllm import SamplingParams

    run_dir, _ = iterate.dirs(config)
    cards, bank_items = bench.load(config, "train")
    bank = {it["item_id"]: it for it in bank_items}
    items = {i: dict(bank[i.split("@")[0]], item_id=i) for i in schedule["items"]}
    width, k = schedule["num_generations"], int(config["k"])
    workers = Workers(config, run_dir)
    decoding = config["decoding"]["train"]
    variant = config["grpo"].get("variant", "full")
    train_seed = int(config["grpo"].get("train_seed", config["seed"]))

    def rollout(prompts: list[str], trainer: Any) -> dict[str, list[Any]]:
        tok = trainer.processing_class
        think = {tok.convert_tokens_to_ids(t) for t in THINK_MARKERS}
        groups = [prompts[i : i + width] for i in range(0, len(prompts), width)]
        if any(len(set(g)) != 1 or len(g) != width for g in groups):
            raise ValueError("every generation must hold whole groups of one pair")
        number = trainer.state.global_step // schedule["updates_per_generation"]
        folder = run_dir / "grpo" / f"gen-{number:04d}"
        expected = schedule["items"][number * len(groups) : (number + 1) * len(groups)]
        if [g[0] for g in groups] != expected:  # e.g. a resumed job whose data skip did not land on this generation
            raise RuntimeError(f"generation {number} received other pairs than the schedule's")
        chosen = [items[g[0]] for g in groups]
        rows = sampling.patient_rows(chosen, cards, "standard", k, ("a", "b"), train_seed)
        cache = folder / "rollout.json"
        if cache.exists():
            calls = read_json(cache)
            if [c["seed"] for c in calls] != [r["seed"] for r in rows]:
                raise RuntimeError(f"{cache} belongs to other pairs")
        else:
            engine = trainer.vllm_generation
            if engine.enable_sleep_mode:
                engine.llm.wake_up(tags=["kv_cache"])
            texts = [
                tok.apply_chat_template(
                    r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                for r in rows
            ]
            if not all(t.endswith(THINK_PREFIX) for t in texts):
                raise ValueError("Qwen3 prompt does not end with the empty thinking block")
            ids = [tok.encode(t, add_special_tokens=False) for t in texts]
            params = [SamplingParams(**decoding, logprobs=0, seed=r["seed"]) for r in rows]
            outs = engine.llm.generate([{"prompt_token_ids": x} for x in ids], params, use_tqdm=False)
            if engine.enable_sleep_mode:
                engine.llm.sleep(level=2)
                engine._llm_weights_sleeping = True
            calls = []
            for row, prompt_ids, out in zip(rows, ids, outs, strict=True):
                seq = out.outputs[0]
                completion = list(seq.token_ids)
                text = tok.decode(completion, skip_special_tokens=True).strip()
                if set(completion) & think or any(m in text for m in THINK_MARKERS):
                    text = ""
                calls.append(
                    {
                        "item_id": row["item_id"],
                        "side": row["side"],
                        "k": row["k"],
                        "seed": row["seed"],
                        "text": text,
                        "finish": seq.finish_reason,
                        "prompt_ids": prompt_ids,
                        "completion_ids": completion,
                        "logprobs": [e[t].logprob for t, e in zip(completion, seq.logprobs, strict=True)],
                    }
                )
            write_json(cache, calls)
        replies = [{key: c[key] for key in ("item_id", "side", "k", "text", "finish")} for c in calls]
        plan, judges = sampling.reading_plan(config)
        read_rows = sampling.reading_rows({it["item_id"]: it for it in chosen}, cards, replies, plan)
        if variant == "no_veto":
            read_rows = [row for row in read_rows if row["key"].split(":")[0] != "fidelity"]
        labels = sampling.read(
            workers,
            judges,
            read_rows,
            config["decoding"]["judge"],
            folder / "labels",
            int(config["inference"]["stage_chunk"]),
        )
        records = sampling.records(chosen, cards, replies, sampling.answers_by_reply(read_rows, labels))
        scores = ratings(config, workers, items, cards, replies, folder / "ratings") if variant == "absolute" else None
        reward = [x for rec in records for x in variant_rewards(rec, variant, replies, scores)]
        if len(reward) != len(calls):
            raise ValueError("One reward per completion required")
        write_json(
            folder / "summary.json",
            {
                "generation": number,
                "pairs": len(chosen),
                "replies": len(calls),
                "mean_reward": sum(reward) / len(reward),
                "variant": variant,
                "valid": sum(map(readings.valid, replies)) / len(reward),
                "faithful": None
                if variant == "no_veto"
                else sum(f for r in records for f in r["faithful"]) / len(reward),
            },
        )
        return {
            "prompt_ids": [c["prompt_ids"] for c in calls],
            "completion_ids": [c["completion_ids"] for c in calls],
            "logprobs": [c["logprobs"] for c in calls],
            "pair_reward": reward,
        }

    return rollout


def pair_reward(completions: list[Any], pair_reward: list[float], **kwargs: Any) -> list[float]:
    return [float(r) for r in pair_reward]


def next_stop(done: int, total: int, chunk: int) -> int:
    """The update a job trains to: the next multiple of ``chunk`` after ``done`` (the trainer's last checkpoint), at
    most ``total``. With the constant learning rate and a checkpoint after every generation, jobs that stop at chunk
    boundaries and resume train exactly as one run would."""
    return min(total, (done // chunk + 1) * chunk)


def checkpoint_step(folder: Path) -> int:
    """The update of the trainer's latest checkpoint (0 if none)."""
    steps = [int(p.name.split("-")[1]) for p in (folder / "trainer").glob("checkpoint-*")]
    return max(steps, default=0)


def train(config: dict[str, Any], stop_at: int | None = None) -> None:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    class StopAt(TrainerCallback):  # a job of a chunked run ends at the chunk boundary, after its checkpoint
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if stop_at is not None and state.global_step >= stop_at:
                control.should_save = True
                control.should_training_stop = True
            return control

    g, s = config["grpo"], config["sft"]
    schedule = plan(config)
    _, ckpt = iterate.dirs(config)
    folder = ckpt / "grpo"
    micro = int(g["micro_batch"])
    samples = int(g["pairs_per_generation"]) * schedule["num_generations"]
    decoding = config["decoding"]["train"]
    args = GRPOConfig(
        output_dir=str(folder / "trainer"),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=int(g["replies_per_update"]) // micro,
        steps_per_generation=samples // micro,
        num_generations=schedule["num_generations"],
        max_steps=schedule["generations"] * schedule["updates_per_generation"],
        learning_rate=float(g["learning_rate"]),
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        beta=0.0,
        epsilon=0.2,
        loss_type="dapo",
        scale_rewards="group",
        temperature=decoding["temperature"],
        top_p=decoding["top_p"],
        max_completion_length=decoding["max_tokens"],
        shuffle_dataset=False,
        seed=int(g.get("train_seed", config["seed"])),
        data_seed=int(g.get("train_seed", config["seed"])),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=float(g["vllm_fraction"]),
        vllm_max_model_length=int(config["inference"]["max_model_len"]),
        vllm_enable_sleep_mode=True,
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        save_steps=schedule["updates_per_generation"],
        save_total_limit=2,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    base = config["rsi"]["base"]
    tokenizer = AutoTokenizer.from_pretrained(base)
    lora = LoraConfig(
        r=int(s["lora_rank"]),
        lora_alpha=int(s["lora_alpha"]),
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = GRPOTrainer(
        model=base,
        reward_funcs=pair_reward,
        args=args,
        processing_class=tokenizer,
        peft_config=lora,
        train_dataset=Dataset.from_dict({"prompt": schedule["items"]}),
        rollout_func=make_rollout(config, schedule),
        callbacks=[StopAt()],
    )
    resume = any((folder / "trainer").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    step = trainer.state.global_step
    tag = "" if step >= args.max_steps else f"-{step}"  # a chunk boundary before the end: the model at that update
    trainer.save_model(str(folder / f"adapter{tag}"))
    merged = trainer.accelerator.unwrap_model(trainer.model).merge_and_unload()
    merged.save_pretrained(str(folder / f"merged{tag}"), max_shard_size="4GB")
    tokenizer.save_pretrained(str(folder / f"merged{tag}"))
    write_json(folder / f"state{tag}.json", {"global_step": step, "log_history": trainer.state.log_history})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Train GRPO (or, with ``grpo.chunk_pairs``, the next chunk of it: one job per chunk, each ending with the
    development check of the model at that point), then the development check."""
    run_dir, ckpt = iterate.dirs(config)
    schedule = plan(config)
    if int(config["grpo"]["gpu"]) not in config["gpus"]:
        raise ValueError("Training GPU outside the configured device list")
    if "variant" in config["grpo"]:
        # Cache the exact schedule and refuse to combine incompatible reward or seed runs.
        frozen = [config["_hash"], digest(schedule), str(ckpt)]
        cached(run_dir / "schedule.json", frozen, lambda: schedule)
        cached(ckpt / "schedule.json", frozen, lambda: frozen)
    write_json(run_dir / "grpo_plan.json", schedule | {"items": len(schedule["items"])})
    folder = ckpt / "grpo"
    total = schedule["generations"] * schedule["updates_per_generation"]
    pairs = config["grpo"].get("chunk_pairs")
    chunk = (
        int(pairs) // int(config["grpo"]["pairs_per_generation"]) * schedule["updates_per_generation"]
        if pairs
        else total
    )
    workers = Workers(config, run_dir)
    try:
        for done in sorted(int(p.name.split("-")[1]) for p in folder.glob("merged-*")):  # a chunk whose check was cut
            if not (run_dir / "dev" / f"grpo-{done}" / "summary.json").exists():
                return finish_chunk(config, workers, folder, run_dir, schedule, done)
        if not (folder / "merged" / "config.json").exists():
            for role, model in sampling.reading_plan(config)[1].items():  # J_train and, if the plan uses it, judge_hi
                workers.ensure(role, model)
            runtime = Path(config["envs"]["runtime"])
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(config["grpo"]["gpu"]),
                TRL_EXPERIMENTAL_SILENCE="1",
                LD_PRELOAD=f"{runtime}/lib/libstdc++.so.6",
                CUDA_HOME=str(runtime),
                PATH=f"{runtime}/bin:{os.environ['PATH']}",
            )
            command = [
                sys.executable,
                "-m",
                "accelerate.commands.launch",
                "--num_machines",
                "1",
                "--num_processes",
                "1",
                "--mixed_precision",
                "bf16",
                "--dynamo_backend",
                "no",
                "--main_process_port",
                str(free_port()),
                "-m",
                "patientrsi.baselines.grpo",
                config["_source"],
                config["run"],  # the run may come from --run, not from the file
                str(next_stop(checkpoint_step(folder), total, chunk)),
            ]
            log = run_dir / "logs" / f"grpo-{time.time_ns()}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as out:
                subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
            if not (folder / "merged" / "config.json").exists():
                return finish_chunk(config, workers, folder, run_dir, schedule, checkpoint_step(folder))
        model = str(folder / "merged")
        if sft.weight_hash(model) == sft.weight_hash(config["rsi"]["base"]):
            raise RuntimeError("GRPO did not change the first attention projection")
        dev = iterate.dev_check(config, workers, model, run_dir / "dev" / "grpo")
    finally:
        workers.stop_all()
    state = read_json(folder / "state.json")
    summary = {"model": model, "replies": schedule["replies"], "updates": state["global_step"], "dev": dev}
    write_json(run_dir / "grpo.json", summary)
    return summary


def finish_chunk(
    config: dict[str, Any], workers: Workers, folder: Path, run_dir: Path, schedule: dict[str, Any], step: int
) -> dict[str, Any]:
    """Development check of the model at a chunk boundary; ``grpo-<update>.json`` records it."""
    model = str(folder / f"merged-{step}")
    if sft.weight_hash(model) == sft.weight_hash(config["rsi"]["base"]):
        raise RuntimeError("GRPO did not change the first attention projection")
    dev = iterate.dev_check(config, workers, model, run_dir / "dev" / f"grpo-{step}")
    replies = (
        step // schedule["updates_per_generation"] * int(config["grpo"]["pairs_per_generation"]) * 2 * int(config["k"])
    )
    summary = {"model": model, "replies": replies, "updates": step, "dev": dev, "partial": True}
    write_json(run_dir / f"grpo-{step}.json", summary)
    return summary


if __name__ == "__main__":
    loaded = configuration.load(sys.argv[1])
    loaded["run"] = sys.argv[2]
    train(loaded, int(sys.argv[3]) if len(sys.argv) > 3 else None)
