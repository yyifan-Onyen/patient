"""Two-field adaptation with the official GRPOTrainer.

Generation and training configuration are from this project's response_study.
Only the order instructions and the corresponding scorer change between arms.
"""

import argparse
import time

from . import field_register as gate
from . import field_task as c
from .assessment import TRIALS
from .curriculum import K, build
from .freeze import commit
from .learn import SAVE, dump, reward
from .response_study import device
from .sample import OUT, model, seed
from .task import cases

BATCH = 256
STEPS = 128


def sampler(rows, tokens, arm, trial, order, folder):
    from vllm import SamplingParams

    def generate(prompts, trainer):
        step = trainer.state.global_step
        indices = order[32 * step : 32 * (step + 1)]
        ix = [i for i in indices for _ in range(K)]
        assert prompts == [str(i) for i in ix] and len(ix) == BATCH
        values = [tokens[i] for i in ix]
        settings = [
            SamplingParams(seed=seed("train", trial, step, j), max_tokens=24, temperature=1.0, top_p=1.0, logprobs=0)
            for j in range(BATCH)
        ]
        now = time.time()
        out = trainer.vllm_generation.llm.generate([dict(prompt_token_ids=x) for x in values], settings, use_tqdm=False)
        completed = []
        probs = []
        rewards = []
        seen = []
        for i, result in zip(ix, out, strict=True):
            r = result.outputs[0]
            hit = c.training(rows[i], r.text, r.finish_reason, arm)
            seen.append([i, r.text, r.finish_reason, hit, len(result.prompt_token_ids), len(r.token_ids)])
            completed.append(list(r.token_ids))
            probs.append([s[u].logprob for u, s in zip(r.token_ids, r.logprobs, strict=True)])
            rewards.append(hit)
        dump(folder / f"draw-{step:03d}.json", dict(samples=seen, seconds=time.time() - now))
        return dict(prompt_ids=values, completion_ids=completed, logprobs=probs, verified=rewards)

    return generate


def train(args):
    b, t, arm = args.size, args.trial, args.arm
    stamp_id = gate.check()
    start = time.time()
    placement = device(b)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    assert t in TRIALS and arm in c.ARMS
    set_seed(t)
    name = c.name(b, arm, t)
    folder = OUT / name
    save = SAVE / name
    folder.mkdir(exist_ok=True)
    rows = cases("train")
    schedule = build(rows, "vanilla", t)
    bs = BATCH
    micro = 32 if b == 4 else 16
    stamp = dict(args=vars(args), plan=schedule, steps=STEPS, lr=1.0e-4, micro=micro, registration=stamp_id)
    commit(folder / "spec.json", stamp)
    if (folder / "done.json").exists():
        print("complete", name)
        return
    dump(folder / "launch.json", dict(start=start, **placement))
    tokenizer = AutoTokenizer.from_pretrained(model(b))
    texts = [
        tokenizer.apply_chat_template(
            [dict(role="user", content=q)], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for q in [c.prompt(c.public(r), arm) for r in rows]
    ]
    common = dict(
        output_dir=str(save),
        max_steps=STEPS,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=bs // micro,
        learning_rate=1.0e-4,
        lr_scheduler_type="constant_with_warmup",
        optim="adamw_torch_fused",
        warmup_steps=5,
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=t,
        data_seed=t,
        bf16=True,
        gradient_checkpointing=False,
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        disable_tqdm=True,
        save_steps=32,
        save_total_limit=None,
        dataloader_num_workers=0,
    )
    kwargs = dict(
        model=model(b),
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"
        ),
    )
    ids = [tokenizer.encode(p, add_special_tokens=False) for p in texts]
    assert max(map(len, ids)) + 24 <= 512
    order = schedule["schedule"]
    assert len(order) * K == 32768
    data = Dataset.from_dict(dict(prompt=list(map(str, order))))
    config = GRPOConfig(
        **common,
        num_generations=K,
        steps_per_generation=bs // micro,
        beta=0.0,
        epsilon=0.2,
        loss_type="dapo",
        scale_rewards="group",
        temperature=1.0,
        top_p=1.0,
        max_completion_length=24,
        shuffle_dataset=False,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.25 if b == 4 else 0.32,
        vllm_max_model_length=512,
        vllm_enable_sleep_mode=False,
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        **kwargs,
        args=config,
        reward_funcs=reward,
        train_dataset=data,
        rollout_func=sampler(rows, ids, arm, t, order, folder),
    )
    assert trainer.__class__ is GRPOTrainer
    ready = time.time()
    resume = bool(list(save.glob("checkpoint-*/trainer_state.json")))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step == STEPS
    if not (save / f"checkpoint-{STEPS}" / "adapter_model.safetensors").exists():
        trainer.save_model(str(save / f"checkpoint-{STEPS}"))
    end = time.time()
    history = trainer.state.log_history
    valid = any(z.get("grad_norm", 0) > 0 for z in history)
    assert len(list(folder.glob("draw-*.json"))) == STEPS
    dump(
        folder / "done.json",
        dict(
            steps=STEPS,
            feedback=32768,
            history=history,
            start=start,
            ready=ready,
            end=end,
            seconds=end - ready,
            total_seconds=end - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            resumed=resume,
            nonzero_gradient=valid,
            **placement,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=(4, 8))
    parser.add_argument("arm", choices=c.ARMS)
    parser.add_argument("trial", type=int, choices=TRIALS)
    train(parser.parse_args())
