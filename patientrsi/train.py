"""One run of one method on one GPU: SFT and GRPO with verl's trainers, DPO with TRL's, which verl does not have.

Every method gets the same updates: their number, the replies in each, the optimizer and the LoRA rank. A step of GRPO
samples 2,048 replies with vLLM and learns from them in 8 updates. Checkpoints are saved as PEFT adapters.
"""

import json
import os
import random
import shutil
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import gettempdir

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, set_seed

from ocd_bench import sampling
from ocd_bench.inference.worker import render
from ocd_bench.store import cached, write_json

from . import data
from .protocol import (
    BATCH,
    CHECKPOINTS,
    CONFIG,
    LINES,
    POLICY,
    RUN,
    RUNS,
    SAMPLING,
    STEPS,
    TRAINING,
    UPDATES,
    K,
    epochs,
    schedule,
)
from .server import Server

# "similarity" is Vanilla GRPO. "reaction" and "identity" are the two updates that Reaction GRPO merges. "unchecked"
# (no case check) and "kl" are ablations of "reaction".
GRPO = ("similarity", "reaction", "identity", "longer", "unchecked", "kl")
METHODS = ("sft", "dpo", *GRPO)
MEMORY = CONFIG["memory"]  # sizes that only have to fit the card and do not change the result
LENGTH = CONFIG["inference"]["max_model_len"]
SAVE = 10  # steps between checkpoints
PER_STEP = UPDATES // STEPS


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


def compose(name, settings, **extra):
    """verl's own configuration ``name`` with our settings. Unknown names are an error in ``settings`` only."""
    from hydra import compose as load
    from hydra import initialize_config_module
    from omegaconf import OmegaConf, open_dict

    with initialize_config_module("verl.trainer.config", version_base=None):
        config = OmegaConf.merge(load(name), settings)
    with open_dict(config):
        return OmegaConf.merge(config, extra)


def optimizer(warmup):
    return dict(
        lr=TRAINING["lr"],
        lr_scheduler_type="constant",
        lr_warmup_steps=warmup,
        weight_decay=0.0,
        clip_grad=1.0,
    )


def model():
    return dict(
        path=POLICY,
        lora_rank=TRAINING["rank"],
        lora_alpha=TRAINING["alpha"],
        use_remove_padding=False,  # packed sequences would need flash-attn
        use_fused_kernels=True,  # logits in chunks, twice as fast. The default of GRPO but not of SFT
        fused_kernel_options=dict(impl_backend="torch"),  # the default TileLang kernel never returns from backward
    )


SDPA = dict(override_config=dict(attn_implementation="sdpa"))


def sft(seed, steps, folder, checkpoints):
    from verl.trainer.sft_trainer import run_sft

    tok, updates = AutoTokenizer.from_pretrained(POLICY), steps * PER_STEP
    rows = [
        dict(
            prompt=tok.encode(render(tok, r["messages"]), add_special_tokens=False),
            reply=[*tok.encode(r["text"], add_special_tokens=False), tok.eos_token_id],
        )
        for r in epochs(data.references(), BATCH * updates, random.Random(seed))
    ]
    settings = dict(
        model=model(),
        optim=optimizer(TRAINING["warmup"] * PER_STEP),  # verl counts every update of SFT as a step
        data=dict(
            train_files=table(folder / "train.parquet", rows),
            custom_cls=dict(path="pkg://patientrsi.plugin", name="Turns"),
            train_batch_size=BATCH,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=MEMORY["micro"]["sft"],
            num_workers=0,
        ),
        trainer=dict(
            default_local_dir=str(checkpoints),
            total_epochs=1,
            total_training_steps=updates,
            save_freq=SAVE * PER_STEP,
            logger=["console", "file"],
        ),
    )
    os.environ |= dict(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1")
    run_sft(compose("sft_trainer_engine", settings, model=SDPA, checkpoint=dict(save_lora_only=True)))


def lines(method, seed, steps):
    """The clinician lines of a run in training order, with what the reward needs to know about each."""
    if method == "similarity":
        return [(r["messages"], r["text"]) for r in epochs(data.references(), LINES * steps, random.Random(seed))]
    cards, pairs = schedule(seed, steps)
    rows = sampling.patient_rows(pairs, cards, "standard", 1, ("a", "b"), seed)
    return [(r["messages"], f"{r['item_id']}/{r['side']}") for r in rows]


def grpo(method, seed, steps, folder, checkpoints, addresses):
    os.environ |= dict(VERL_USE_EXTERNAL_MODULES="patientrsi.plugin", PATIENT_SEED=str(seed))
    from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    rows = [
        dict(
            prompt=[dict(role=m["role"], content=m["content"]) for m in messages],
            data_source=method,
            reward_model=dict(ground_truth=truth),
            extra_info=dict(index=i),
        )
        for i, (messages, truth) in enumerate(lines(method, seed, steps))
    ]
    file = table(folder / "train.parquet", rows)
    micro, offload = MEMORY["micro"]["grpo"], MEMORY["offload"]
    actor = dict(
        ppo_mini_batch_size=TRAINING["batch"],
        ppo_epochs=1,
        use_dynamic_bsz=False,
        ppo_micro_batch_size_per_gpu=micro,
        clip_ratio=0.2,
        use_kl_loss=method == "kl",
        kl_loss_coef=TRAINING["kl"],
        optim=optimizer(TRAINING["warmup"]),
        # Without use_orig_params the first offload leaves a copy of the model on the card.
        fsdp_config=dict(param_offload=offload, optimizer_offload=offload, use_orig_params=offload),
    )
    rollout = dict(
        name="vllm",
        load_format="auto",  # the engine reads the base weights itself and only the LoRA weights are sent to it
        n=K,
        temperature=SAMPLING["train"]["temperature"],
        top_p=SAMPLING["train"]["top_p"],
        tensor_model_parallel_size=1,
        gpu_memory_utilization=MEMORY["rollout"],
        max_model_len=LENGTH,
        log_prob_micro_batch_size_per_gpu=micro,
        seed=seed,
    )
    settings = dict(
        data=dict(
            train_files=file,
            val_files=file,
            train_batch_size=LINES,
            max_prompt_length=LENGTH - SAMPLING["train"]["max_tokens"],
            max_response_length=SAMPLING["train"]["max_tokens"],
            shuffle=False,
            dataloader_num_workers=0,
        ),
        actor_rollout_ref=dict(
            model=model(), actor=actor, rollout=rollout, ref=dict(log_prob_micro_batch_size_per_gpu=micro)
        ),
        algorithm=dict(
            adv_estimator="identity" if method == "identity" else "grpo",
            rollout_correction=dict(bypass_mode=True),  # the old log-probabilities are those of the sampler
        ),
        critic=dict(enable=False),
        reward=dict(
            reward_manager=dict(
                source="importlib",
                name="Similar" if method == "similarity" else "Contrast",
                module=dict(path="pkg://patientrsi.plugin"),
            ),
            num_workers=16,
        ),
        trainer=dict(
            total_epochs=1,
            total_training_steps=steps,
            n_gpus_per_node=1,
            val_before_train=False,
            save_freq=SAVE,
            default_local_dir=str(checkpoints),
            rollout_data_dir=str(folder / "updates"),
            logger=["console", "file"],
        ),
    )
    config = compose(
        "ppo_trainer",
        settings,
        data=dict(apply_chat_template_kwargs=dict(enable_thinking=False)),
        actor_rollout_ref=dict(model=SDPA, actor=dict(checkpoint=dict(save_lora_only=True))),
        ray_kwargs=dict(ray_init=dict(address="local", num_cpus=32, object_store_memory=8 * 2**30)),
        patient=dict(method=method, seed=seed) | addresses,
    )
    validate_config(config, need_reference_policy(config), need_critic(config))
    run_ppo(config, TaskRunnerV1)


def dpo(seed, steps, checkpoints):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    tok, pairs, micro = AutoTokenizer.from_pretrained(POLICY), BATCH // 2, MEMORY["micro"]["dpo"]
    rows = [
        dict(prompt=render(tok, r["messages"]), chosen=r["chosen"], rejected=r["rejected"])
        for r in epochs(data.pairs(), pairs * steps * PER_STEP, random.Random(seed))
    ]
    args = DPOConfig(
        output_dir=str(checkpoints),
        beta=TRAINING["dpo_beta"],
        max_steps=steps * PER_STEP,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=pairs // micro,
        learning_rate=TRAINING["lr"],
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=TRAINING["warmup"] * PER_STEP,
        optim="adamw_torch_fused",
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=seed,
        data_seed=seed,
        bf16=True,
        gradient_checkpointing=False,
        model_init_kwargs=dict(dtype="bfloat16", attn_implementation="sdpa"),
        max_length=LENGTH,
        logging_steps=1,
        report_to="none",
        save_steps=steps * PER_STEP,
        disable_tqdm=True,
    )
    lora = LoraConfig(
        r=TRAINING["rank"], lora_alpha=TRAINING["alpha"], target_modules="all-linear", task_type="CAUSAL_LM"
    )
    trainer = DPOTrainer(
        model=POLICY, processing_class=tok, peft_config=lora, args=args, train_dataset=Dataset.from_list(rows)
    )
    trainer.train(resume_from_checkpoint=any(checkpoints.glob("checkpoint-*/trainer_state.json")) or None)
    return trainer.state.log_history


@contextmanager
def served(method, judge, folder):
    """The judge and, for the identity reward, the untrained policy. In the main study they are the same model."""
    names = {judge: MEMORY["judges"][judge]}
    if method == "identity":
        names.setdefault(CONFIG["policy"], MEMORY["base"])
    address = {name: str(Path(gettempdir()) / f"{name}.sock") for name in names}
    with ExitStack() as stack:
        for name, fraction in names.items():
            stack.enter_context(Server(name, fraction, address[name], folder / f"server-{name}.log"))
        yield dict(judge=judge, judge_address=address[judge], base_address=address.get(CONFIG["policy"]))


def export(checkpoints, per_step=1):
    """Write the LoRA weights of verl's checkpoints as PEFT adapters."""
    from peft import LoraConfig
    from safetensors.torch import save_file

    for file in checkpoints.glob("global_step_*/**/model_world_size_1_rank_0.pt"):
        state = torch.load(file, map_location="cpu", weights_only=False)
        state = {
            k.replace(".default.", "."): getattr(v, "_local_tensor", v).contiguous()
            for k, v in state.items()
            if ".lora_" in k
        }
        step = int(file.relative_to(checkpoints).parts[0].rsplit("_", 1)[1]) // per_step
        dest = checkpoints / f"checkpoint-{step}"
        dest.mkdir(exist_ok=True)
        save_file(state, dest / "adapter_model.safetensors", metadata={"format": "pt"})
        LoraConfig(
            r=TRAINING["rank"],
            lora_alpha=TRAINING["alpha"],
            target_modules=sorted({k.split(".lora_")[0].rsplit(".", 1)[1] for k in state}),
            task_type="CAUSAL_LM",
            base_model_name_or_path=POLICY,
            inference_mode=True,
        ).save_pretrained(dest)


def start_from(source, checkpoints):
    """verl resumes from the last checkpoint in the folder of a run."""
    last = f"global_step_{STEPS}"
    if not (checkpoints / last).exists():
        shutil.copytree(source / last, checkpoints / last)
        shutil.copy(source / "latest_checkpointed_iteration.txt", checkpoints)


def train(method, seed, judge=None, smoke=False):
    start, gpu, judge = time.time(), int(os.environ["CUDA_VISIBLE_DEVICES"]), judge or CONFIG["judge"]
    if gpu not in CONFIG["gpus"]:
        raise ValueError(f"GPU {gpu} is not allowed")
    judged = method in GRPO and method != "similarity"
    name = method if judge == CONFIG["judge"] or not judged else f"{method}.{judge}"
    name, steps = f"{name}-{seed}" + ("-smoke" if smoke else ""), 2 if smoke else STEPS * (1 + (method == "longer"))
    folder, checkpoints = RUNS / RUN / name, CHECKPOINTS / RUN / name
    spec = dict(method=method, seed=seed, policy=CONFIG["policy"], training=TRAINING, steps=steps)
    if judged:
        spec |= dict(judge=judge, questions=CONFIG["judges"][judge])
    cached(folder / "spec.json", spec, lambda: spec)
    if (folder / "done.json").exists():
        return print("Already trained", name)
    write_json(folder / "launch.json", dict(pid=os.getpid(), gpu=gpu, start=start))
    set_seed(seed)
    log = folder / "metrics.jsonl"
    if log.exists():  # verl begins a new log when it resumes a run
        log.rename(folder / f"metrics-{start:.0f}.jsonl")
    os.environ["VERL_FILE_LOGGER_PATH"] = str(log)
    if method == "dpo":
        history = dpo(seed, steps, checkpoints)
    else:
        if method == "sft":
            sft(seed, steps, folder, checkpoints)
        else:
            if method == "longer":  # goes on from the end of the reaction run, with the state of its optimizer
                method = "reaction"
                start_from(CHECKPOINTS / RUN / f"{method}-{seed}", checkpoints)
            with served(method, judge, folder) if judged else nullcontext({}) as addresses:
                grpo(method, seed, steps, folder, checkpoints, addresses)
        export(checkpoints, PER_STEP if method == "sft" else 1)
        rows = [
            json.loads(x) for f in (*sorted(folder.glob("metrics-*.jsonl")), log) for x in f.read_text().splitlines()
        ]
        history = list({r["step"]: r for r in rows}.values())
    write_json(folder / "done.json", spec | dict(gpu=gpu, seconds=time.time() - start, history=history))
