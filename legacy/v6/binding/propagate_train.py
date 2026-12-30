"""Fit a rank-matched adapter on the fixed, completed supervision table."""

import argparse
import os
import time
from dataclasses import asdict

from .assessment import identity
from .freeze import attest, commit, hashof, load
from .learn import SAVE, render
from .propagate import ARMS, BATCH, LR, OUT, ROOT, SIZES, STEPS, TRIALS, examples, mode, name, scope
from .response_study import device
from .sample import model


def tokenize(b, arm, t, tokenizer):
    pairs, labels = examples(b, t, arm)
    data = []
    counts = [0, 0]
    for q, y in pairs:
        prompt = render(tokenizer, asdict(q), mode(arm))
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        target = [*tokenizer.encode(y, add_special_tokens=False), tokenizer.eos_token_id]
        assert len(ids) + len(target) <= 512
        counts[0] += len(ids)
        counts[1] += len(target)
        data.append(dict(input_ids=ids + target, labels=[-100] * len(ids) + target))
    return data, labels, counts


def train(b, arm, t):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    placement = device(b)
    attest(str(b))
    tic = time.time()
    registration = load(ROOT / "training.json")
    assert registration == scope()
    tag = name(b, arm, t)
    out = OUT / tag
    save = SAVE / tag
    if (out / "done.json").exists():
        assert load(out / "spec.json")["design"] == hashof(registration)
        print("completed", tag)
        return
    base = model(b)
    tokenizer = AutoTokenizer.from_pretrained(base)
    data, labels, counts = tokenize(b, arm, t, tokenizer)
    assert labels == registration["labels"][tag] and len(data) == STEPS * BATCH
    micro = 16 if b == 4 else 8
    commit(
        out / "spec.json",
        dict(
            name=tag,
            base=base,
            arm=arm,
            trial=t,
            micro=micro,
            design=hashof(registration),
            size=b,
            plan=labels,
            input=counts[0],
            output=counts[1],
        ),
    )
    commit(out / f"launch-{os.getpid()}.json", dict(time=tic, **placement))
    set_seed(t)
    config = SFTConfig(
        output_dir=str(save),
        max_steps=STEPS,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=BATCH // micro,
        learning_rate=LR,
        lr_scheduler_type="constant_with_warmup",
        optim="adamw_torch_fused",
        warmup_steps=5,
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=t,
        data_seed=t,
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
        max_length=512,
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(
        model=base, processing_class=tokenizer, args=config, peft_config=lora, train_dataset=Dataset.from_list(data)
    )
    ready = time.time()
    resume = bool(list(save.glob("checkpoint-*/trainer_state.json")))
    trainer.train(resume_from_checkpoint=resume or None)
    end = time.time()
    assert trainer.state.global_step == STEPS
    target = save / f"checkpoint-{STEPS}"
    assert (target / "adapter_model.safetensors").is_file()
    history = trainer.state.log_history
    assert any(v.get("grad_norm", 0) > 0 for v in history)
    commit(
        out / "done.json",
        dict(
            start=tic,
            ready=ready,
            end=end,
            steps=STEPS,
            feedback=labels["feedback"],
            seconds=end - ready,
            total_seconds=end - tic,
            resumed=resume,
            history=history,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            weights=[identity(str(target / f)) for f in ("adapter_model.safetensors", "adapter_config.json")],
            **placement,
        ),
    )
    print("Final checkpoint", target, end - tic, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("b", type=int, choices=SIZES)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("trial", type=int, choices=TRIALS)
    a = p.parse_args()
    train(a.b, a.arm, a.trial)
