"""One run of one method on one GPU with the official TRL trainers. Every method gets the same number of replies."""

import os
import time
from contextlib import nullcontext

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from ocd_bench.inference.worker import render
from ocd_bench.store import cached, write_json

from . import data
from .judge import Judge
from .protocol import CHECKPOINTS, CONFIG, LINES, POLICY, RESPONSES, RUN, RUNS, SAMPLING, STEPS, TRAINING, K, schedule

# method -> which trainer, and for GRPO which reward. "similarity" is Vanilla GRPO. "reaction" and "identity" are the
# two updates that Reaction GRPO merges. "unchecked" (no case check) and "kl" are ablations of "reaction".
GRPO = ("similarity", "reaction", "identity", "unchecked", "kl")
METHODS = ("sft", "dpo", *GRPO)


def settings(method, steps, folder, seed):
    """Arguments shared by all trainers. Microbatches differ with memory and are accumulated to a full update."""
    rows = RESPONSES // 2 if method == "dpo" else RESPONSES  # a preference pair holds two replies
    micro = TRAINING["micro"]["grpo" if method in GRPO else method]
    if rows % micro:
        raise ValueError("The microbatch must divide an update")
    return dict(
        output_dir=str(folder),
        max_steps=steps,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=rows // micro,
        learning_rate=TRAINING["lr"],
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=TRAINING["warmup"],
        optim="adamw_torch_fused",
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=seed,
        data_seed=seed,
        bf16=True,
        gradient_checkpointing=False,
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        save_steps=25,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )


def sft(common, shared, seed):
    tok = shared["processing_class"]

    def encode(row):
        x = tok.encode(render(tok, row["messages"]), add_special_tokens=False)
        y = [*tok.encode(row["text"], add_special_tokens=False), tok.eos_token_id]
        return dict(input_ids=x + y, labels=[-100] * len(x) + y)

    rows = data.epochs(data.references(), RESPONSES * common["max_steps"], seed)
    args = SFTConfig(**common, max_length=3072)
    return SFTTrainer(**shared, args=args, train_dataset=Dataset.from_list([encode(r) for r in rows]))


def dpo(common, shared, seed):
    rows = data.epochs(data.pairs(), RESPONSES // 2 * common["max_steps"], seed)
    rows = [
        dict(prompt=render(shared["processing_class"], r["messages"]), chosen=r["chosen"], rejected=r["rejected"])
        for r in rows
    ]
    args = DPOConfig(**common, max_length=3072, beta=TRAINING["dpo_beta"])
    return DPOTrainer(**shared, args=args, train_dataset=Dataset.from_list(rows))


def grpo(common, shared, seed, method, folder, judge):
    from .rollout import Contrast, Similar

    steps = common["max_steps"]
    if method == "similarity":
        rollout = Similar(folder / "updates", data.epochs(data.references(), LINES * steps, seed), seed)
    else:
        rollout = Contrast(folder / "updates", *schedule(seed), seed, judge, method)
    order = [name for step in range(steps) for name in rollout.names(step)]
    args = GRPOConfig(
        **common,
        steps_per_generation=common["gradient_accumulation_steps"],
        num_generations=K,
        beta=TRAINING["kl"] if method == "kl" else 0.0,
        epsilon=0.2,
        loss_type="dapo",
        scale_rewards="none" if method == "identity" else "group",  # its rewards are finished advantages
        temperature=SAMPLING["train"]["temperature"],
        top_p=SAMPLING["train"]["top_p"],
        max_completion_length=SAMPLING["train"]["max_tokens"],
        shuffle_dataset=False,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=TRAINING["vllm_fraction"],
        vllm_max_model_length=3072,
        vllm_enable_sleep_mode=False,
        remove_unused_columns=False,
    )
    return GRPOTrainer(
        **shared,
        args=args,
        reward_funcs=lambda score, **_: list(score),
        train_dataset=Dataset.from_dict({"prompt": order}),
        rollout_func=rollout,
    )


def train(method, seed, smoke=False, judge_fraction=0.25):
    start, gpu = time.time(), int(os.environ["CUDA_VISIBLE_DEVICES"])
    if gpu not in CONFIG["gpus"]:
        raise ValueError(f"GPU {gpu} is not allowed")
    set_seed(seed)
    name, steps = f"{method}-{seed}" + ("-smoke" if smoke else ""), 2 if smoke else STEPS
    folder, checkpoints = RUNS / RUN / name, CHECKPOINTS / RUN / name
    common = settings(method, steps, checkpoints, seed)
    judged = method in GRPO and method != "similarity"
    spec = dict(method=method, seed=seed, policy=CONFIG["policy"], training=TRAINING, steps=steps)
    if judged:
        spec |= dict(judge=CONFIG["judge"], questions=CONFIG["judges"][CONFIG["judge"]])
    cached(folder / "spec.json", spec, lambda: spec)
    if (folder / "done.json").exists():
        return print("Already trained", name)
    write_json(folder / "launch.json", dict(pid=os.getpid(), gpu=gpu, start=start))
    lora = LoraConfig(
        r=TRAINING["rank"], lora_alpha=TRAINING["alpha"], target_modules="all-linear", task_type="CAUSAL_LM"
    )
    shared = dict(model=POLICY, processing_class=AutoTokenizer.from_pretrained(POLICY), peft_config=lora)
    # The judge starts first, because the trainer's own engine takes a share of the memory that is left.
    with Judge(CONFIG["judge"], gpu, judge_fraction) if judged else nullcontext() as judge:
        if method in GRPO:
            trainer = grpo(common, shared, seed, method, folder, judge)
        else:
            trainer = dict(sft=sft, dpo=dpo)[method](common, shared, seed)
        ready = time.time()
        trainer.train(resume_from_checkpoint=any(checkpoints.glob("checkpoint-*/trainer_state.json")) or None)
    if trainer.state.global_step != steps:
        raise RuntimeError("Training stopped early")
    done = dict(gpu=gpu, seconds=time.time() - ready, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    write_json(folder / "done.json", spec | done | dict(history=trainer.state.log_history))
