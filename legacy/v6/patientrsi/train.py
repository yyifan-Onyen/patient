"""Single-GPU TRL trainers with a common response budget. Run via scripts/acl.sh."""

import os
import random
import shutil
import time

from ocd_bench import bench
from ocd_bench.inference.worker import render
from ocd_bench.store import cached, read_json, read_jsonl, write_json

from .online import SPEAKER, origin
from .protocol import BASE, BATCH, CKPT, CONFIG, EXP, PAIRS, ROOT, STEPS, TRAIN, K, schedule

OFFLINE = ("sft", "dpo")
ONLINE = ("vanilla", "paired", "anchor", "direct", "separate", "absolute", "no_veto", "silent", "replace")
CROSS = (*SPEAKER, "vanilla_kl", "vanilla_branch")
METHODS = OFFLINE + ONLINE + CROSS


def budget(method, micro):
    rows = BATCH // (2 if method == "dpo" else 1)
    if rows % micro or PAIRS * 2 * K != BATCH:
        raise ValueError("Microbatch must divide a complete update")
    return rows, rows // micro


def offline_data(tokenizer, method, seed, size, smoke):
    if method == "sft":
        from .examples import session_rows

        data = session_rows(*bench.load(CONFIG, "train"))

        def encode(row):
            messages = row["messages"]
            x = tokenizer.encode(render(tokenizer, messages[:-1]), add_special_tokens=False)
            y = [*tokenizer.encode(messages[-1]["content"], add_special_tokens=False), tokenizer.eos_token_id]
            return {"input_ids": x + y, "labels": [-100] * len(x) + y}
    else:
        data = read_jsonl(ROOT / "preferences" / ("checked-pilot.jsonl" if smoke else "pairs.jsonl"))

        def encode(row):
            return {"prompt": render(tokenizer, row["messages"]), "chosen": row["chosen"], "rejected": row["rejected"]}

    if not data:
        raise ValueError("Missing offline examples")
    print("Source examples", len(data))
    rng = random.Random(seed)
    indices = []
    while len(indices) < size:
        indices.extend(rng.sample(range(len(data)), len(data)))
    rows = {i: encode(data[i]) for i in sorted(set(indices[:size]))}
    return [rows[i] for i in indices[:size]]


def continue_from(start, save, order):
    """Copy the checkpoint that a run continues from, once both are known to see the same prompts in the same order."""
    if read_json(ROOT.parent / start["run"] / start["name"] / "schedule.json")["result"] != order:
        raise ValueError("The first part was trained on other prompts")
    if not list(save.glob("checkpoint-*/trainer_state.json")):
        part = f"checkpoint-{start['step']}"
        shutil.rmtree(save / "copy", ignore_errors=True)
        shutil.copytree(CKPT.parent / start["run"] / start["name"] / part, save / "copy")
        (save / "copy").rename(save / part)


def train(method, seed, smoke=False, micro=None, tag=None, checkpointing=False):
    started = time.time()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if gpu not in [str(i) for i in CONFIG["gpus"]]:
        raise ValueError("Use one allowed GPU")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    set_seed(seed)
    name = tag or f"{method}-{seed}" + ("-smoke" if smoke else "")
    if not name or any(not (c.isalnum() or c in "-_") for c in name):
        raise ValueError("Invalid job name")
    run, save = ROOT / name, CKPT / name
    steps = 1 if smoke else STEPS
    micro = micro or EXP["micro"].get(method, EXP["micro"]["online"])
    rows, accum = budget(method, micro)
    spec = dict(method=method, seed=seed, steps=steps, config=CONFIG["_hash"], micro=micro, checkpointing=checkpointing)
    spec |= origin(method, seed)
    # Early v6 launches also loaded archived training defaults. Only permit
    # reuse if every effective training and sampling setting still matches.
    if (run / "spec.json").exists() and (ROOT / "initial-config.json").exists():
        original = read_json(ROOT / "initial-config.json")
        previous = read_json(run / "spec.json")["result"]
        keys = ("models", "bench", "decoding", "k")
        comparable = all(original[k] == CONFIG[k] for k in keys)
        comparable &= original["rsi"]["admission"] == CONFIG["rsi"]["admission"]
        comparable &= original["experiment"] | {"micro": EXP["micro"]} == EXP
        if comparable and previous["config"] == original["_hash"]:
            spec["config"] = original["_hash"]
    cached(run / "spec.json", spec, lambda: spec)
    if (run / "done.json").exists():
        print("Already trained", name)
        return
    write_json(run / "launch.json", dict(pid=os.getpid(), gpu=gpu, start=started))
    cfg = dict(
        output_dir=str(save),
        max_steps=steps,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        learning_rate=EXP["lr"],
        lr_scheduler_type=EXP["scheduler"],
        optim=EXP["optimizer"],
        warmup_steps=EXP["warmup"],
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=seed,
        data_seed=seed,
        bf16=True,
        gradient_checkpointing=checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if checkpointing else None,
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        save_steps=25,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    tok = AutoTokenizer.from_pretrained(BASE)
    lora = LoraConfig(
        r=EXP["rank"],
        lora_alpha=EXP["alpha"],
        lora_dropout=EXP["dropout"],
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    kwargs = dict(model=BASE, processing_class=tok, peft_config=lora)
    if method in OFFLINE:
        data = offline_data(tok, method, seed, rows * steps, smoke)
        kwargs["train_dataset"] = Dataset.from_list(data)
        if method == "sft":
            trainer = SFTTrainer(**kwargs, args=SFTConfig(**cfg, max_length=3072))
        else:
            trainer = DPOTrainer(**kwargs, args=DPOConfig(**cfg, max_length=3072, beta=0.1))
    else:
        from .online import OWN_ADVANTAGE, prompt_order, reward, rollout

        cards, pairs = schedule(seed, replace=method == "replace")
        pairs = pairs[: steps * PAIRS]
        order, width = prompt_order(pairs, method)
        cached(run / "schedule.json", order, lambda: order)
        if "origin" in spec:
            continue_from(spec["origin"], save, order)
        args = GRPOConfig(
            **cfg,
            steps_per_generation=accum,
            num_generations=width,
            beta=EXP["kl"] if method == "vanilla_kl" else 0.0,
            epsilon=0.2,
            loss_type="dapo",
            scale_rewards="none" if method in OWN_ADVANTAGE else "group",
            temperature=TRAIN["temperature"],
            top_p=TRAIN["top_p"],
            max_completion_length=TRAIN["max_tokens"],
            shuffle_dataset=False,
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=EXP["vllm_fraction"],
            vllm_max_model_length=3072,
            vllm_enable_sleep_mode=False,
            remove_unused_columns=False,
        )
        trainer = GRPOTrainer(
            **kwargs,
            args=args,
            reward_funcs=reward,
            train_dataset=Dataset.from_dict({"prompt": order}),
            rollout_func=rollout(cards, pairs, method, seed, run),
        )
    ready = time.time()
    resume = bool(list(save.glob("checkpoint-*/trainer_state.json")))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step == steps
    if smoke:
        trainer.save_model(str(save / "pilot"))
    end = time.time()
    write_json(
        run / "done.json",
        spec
        | dict(
            ready=ready,
            start=started,
            end=end,
            gpu=gpu,
            seconds=end - ready,
            total_seconds=end - started,
            resumed=resume,
            replies=steps * BATCH,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            history=trainer.state.log_history,
        ),
    )
