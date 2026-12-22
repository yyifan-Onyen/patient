"""LoRA SFT with the repository's LlamaFactory (GOAL §3.4 step 4; SFT baseline §4.3).

``train`` writes the rows as a sharegpt dataset with the LlamaFactory train and export arguments, runs
scripts/sft_train.sh (loss-mask audit, training, merge) on one allowed GPU, checks that the weights changed and writes a
receipt. Calling it again with the same plan returns the stored model (resume); a different plan for the same
folder is an error.
"""

import hashlib
import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from ocd_bench.store import digest, read_json, write_json

PROBE = "model.layers.0.self_attn.q_proj.weight"


def weight_hash(model: str | Path) -> str:
    """sha256 of the first attention projection, read straight from the safetensors files."""
    for path in sorted(Path(model).glob("*.safetensors")):
        with path.open("rb") as stream:
            width = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(width))
            if PROBE in header:
                start, end = header[PROBE]["data_offsets"]
                stream.seek(8 + width + start)
                return hashlib.sha256(stream.read(end - start)).hexdigest()
    raise RuntimeError(f"No {PROBE} under {model}")


def dataset_info() -> dict[str, Any]:
    tags = {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}
    tags["system_tag"] = "system"
    return {
        "patient": {
            "file_name": "train.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": tags,
        }
    }


def train_args(sft: dict[str, Any], parent: str, attempt: Path) -> dict[str, Any]:
    devices = len(sft["gpus"])
    accumulation = int(sft["effective_batch"]) // (int(sft["per_device_batch"]) * devices)
    if accumulation * int(sft["per_device_batch"]) * devices != int(sft["effective_batch"]):
        raise ValueError("effective_batch must be a multiple of per_device_batch x GPUs")
    return {
        "stage": "sft",
        "do_train": True,
        "model_name_or_path": parent,
        "template": "qwen3",
        "enable_thinking": False,
        "finetuning_type": "lora",
        "lora_target": "all",
        "lora_rank": sft["lora_rank"],
        "lora_alpha": sft["lora_alpha"],
        "lora_dropout": sft["lora_dropout"],
        "dataset_dir": str(attempt / "data"),
        "dataset": "patient",
        "cutoff_len": sft["cutoff_len"],
        "train_on_prompt": False,
        "mask_history": True,
        "packing": False,
        "overwrite_cache": True,
        "output_dir": str(attempt / "adapter"),
        "per_device_train_batch_size": sft["per_device_batch"],
        "gradient_accumulation_steps": accumulation,
        "learning_rate": sft["learning_rate"],
        "lr_scheduler_type": sft["scheduler"],
        "warmup_ratio": sft["warmup_ratio"],
        "num_train_epochs": sft["epochs"],
        "bf16": True,
        "flash_attn": "sdpa",
        "gradient_checkpointing": True,
        "report_to": "none",
        "logging_steps": 1,
        "save_strategy": "no",
        "preprocessing_num_workers": 4,
        "dataloader_num_workers": 0,
        "seed": sft["seed"],
        "data_seed": sft["seed"],
        "plot_loss": False,
        "disable_tqdm": True,
    } | ({"max_steps": int(sft["max_steps"])} if sft.get("max_steps") else {})


def export_args(parent: str, attempt: Path) -> dict[str, Any]:
    return {
        "model_name_or_path": parent,
        "adapter_name_or_path": str(attempt / "adapter"),
        "template": "qwen3",
        "enable_thinking": False,
        "finetuning_type": "lora",
        "export_dir": str(attempt / "merged"),
        "export_size": 4,
        "export_device": "cpu",
        "infer_dtype": "bfloat16",
    }


def train(config: dict[str, Any], folder: Path, parent: str, rows: list[dict[str, Any]], log_dir: Path) -> str:
    """LoRA SFT of ``parent`` on ``rows`` ({messages: [system, user, assistant]}); returns the merged model path."""
    sft = config["sft"]
    plan = {"parent": parent, "rows": digest(rows), "sft": sft}
    receipt = folder / "training.json"
    if receipt.exists():
        prior = read_json(receipt)
        if prior["plan"] != plan:
            raise RuntimeError(f"{folder} was trained with another plan; use a new folder")
        return str(prior["model"])
    attempt = folder / f"attempt-{time.time_ns()}"
    write_json(attempt / "data" / "train.json", rows)
    write_json(attempt / "data" / "dataset_info.json", dataset_info())
    (attempt / "train_args.yaml").write_text(yaml.safe_dump(train_args(sft, parent, attempt), sort_keys=False))
    (attempt / "export_args.yaml").write_text(yaml.safe_dump(export_args(parent, attempt), sort_keys=False))
    log = log_dir / f"sft-{folder.name}-{attempt.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    script = Path(config["repo"]) / "scripts" / "sft_train.sh"
    gpus = [str(g) for g in sft["gpus"]]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(gpus),
        NPROC_PER_NODE=str(len(gpus)),
        FORCE_TORCHRUN="1" if len(gpus) > 1 else "0",
    )
    with log.open("w") as out:
        subprocess.run(["bash", str(script), str(attempt)], stdout=out, stderr=subprocess.STDOUT, check=True, env=env)
    model = attempt / "merged"
    before, after = weight_hash(parent), weight_hash(model)
    if before == after:
        raise RuntimeError("The first attention projection did not change in training")
    state = read_json(attempt / "adapter" / "trainer_state.json")
    write_json(
        receipt,
        {
            "plan": plan,
            "model": str(model),
            "parent_q_proj": before,
            "q_proj": after,
            "rows": len(rows),
            "updates": state["global_step"],
            "loss": [x["loss"] for x in state["log_history"] if "loss" in x],
            "mask_audit": read_json(attempt / "mask_audit.json"),
            "log": str(log),
        },
    )
    return str(model)
