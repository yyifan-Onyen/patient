"""Matched direction experiment using the unchanged survey and TRL driver."""

import argparse
import json
import time

from .assessment import TRIALS, K, identity
from .direction import ARM, read
from .learn import SAVE, dump, reward, rollout
from .response_study import device
from .sample import OUT, model
from .task import cases


def train(a):
    started = time.time()
    placement = device(a.b)
    gpu = placement["gpu"]
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(a.trial)
    b = a.b
    name = f"base-{b}-{a.method}-{a.trial}"
    logs = OUT / name
    save = SAVE / name
    logs.mkdir(exist_ok=True)
    rows = cases("train")
    m = read(b, a.trial, a.method)
    steps = m["steps"]
    assert steps == 96
    bs = 256
    micro = 32 if b == 4 else 16
    accum = bs // micro
    files = (
        "task",
        "learn",
        "curriculum",
        "sample",
        "assessment",
        "direction",
        "direction_train",
        "imbalance",
        "response_study",
    )
    stamp = {
        "args": vars(a),
        "steps": steps,
        "micro": micro,
        "plan": m,
        "code": {k: identity("binding/" + k + ".py") for k in files},
    }
    spec = logs / "spec.json"
    if spec.exists():
        if json.loads(spec.read_text()) != stamp:
            raise RuntimeError("Attempt to mix specs")
    else:
        dump(spec, stamp)
    if (logs / "done.json").exists():
        print("done", name)
        return
    dump(logs / "launch.json", placement | dict(start=started))
    base = model(b)
    tok = AutoTokenizer.from_pretrained(base)
    common = dict(
        output_dir=str(save),
        max_steps=steps,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accum,
        learning_rate=a.lr,
        lr_scheduler_type="constant_with_warmup",
        optim="adamw_torch_fused",
        warmup_steps=min(5, steps - 1),
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=a.trial,
        data_seed=a.trial,
        bf16=True,
        gradient_checkpointing=False,
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        logging_steps=1,
        report_to="none",
        save_strategy="steps",
        save_steps=32,
        save_total_limit=None,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    settings = dict(model=base, processing_class=tok, peft_config=lora)
    order = m["schedule"][: 32 * steps]
    grpo = GRPOConfig(
        **common,
        steps_per_generation=accum,
        num_generations=K,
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
        **settings,
        args=grpo,
        reward_funcs=reward,
        train_dataset=Dataset.from_dict({"prompt": list(map(str, order))}),
        rollout_func=rollout(rows, order, a.mode, a.trial, logs),
    )
    ready = time.time()
    resume = bool(list(save.glob("checkpoint-*/trainer_state.json")))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step == steps
    if not (save / f"checkpoint-{steps}" / "adapter_model.safetensors").exists():
        trainer.save_model(str(save / f"checkpoint-{steps}"))
    end = time.time()
    stats = trainer.state.log_history
    assert any(v.get("grad_norm", 0) > 0 for v in stats)
    dump(
        logs / "done.json",
        dict(
            start=started,
            ready=ready,
            end=end,
            seconds=end - ready,
            total_seconds=end - started,
            steps=steps,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            history=stats,
            gpu=gpu,
            resumed=resume,
            feedback=steps * 256 + 8192,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("b", type=int, choices=[4, 8])
    p.add_argument("method", choices=list(ARM))
    p.add_argument("trial", type=int, choices=TRIALS)
    p.set_defaults(mode="base", lr=1.0e-4)
    train(p.parse_args())
