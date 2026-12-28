"""A single-GPU vLLM worker that serves chat batches over a Unix socket (GOAL §2.5: all inference uses vLLM).

Thinking mode is disabled: a rendered Qwen3 prompt must end with the empty thinking block, and a
reply that still contains a thinking marker is returned as empty text. A request may restrict the output to a fixed
set of choices (judge readings, GOAL §2.4). Started by ``scripts/worker.sh`` through ``ocd_bench.inference.client``.
"""

import argparse
import json
import math
import os
import socketserver
import traceback
from pathlib import Path
from typing import Any

THINK_PREFIX = "<think>\n\n</think>\n\n"
THINK_MARKERS = ("<think>", "</think>")


def build(args: argparse.Namespace) -> tuple[Any, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engine = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.fraction,
        dtype="bfloat16",
        disable_log_stats=True,
        generation_config="vllm",
        seed=0,
    )
    return tokenizer, engine


def render(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if "enable_thinking" in (tokenizer.chat_template or "") and not prompt.endswith(THINK_PREFIX):
        raise ValueError("Qwen3 prompt does not end with the empty thinking block")
    if "<|channel|>" in (tokenizer.chat_template or ""):
        prompt += "<|channel|>final<|message|>"  # gpt-oss: answer directly, without an analysis channel
    return prompt


def generate(tokenizer: Any, engine: Any, job: dict[str, Any]) -> list[dict[str, Any]]:
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    vocab = tokenizer.get_vocab()  # other model families map an unknown marker to a token they do emit
    think_ids = {vocab[t] for t in THINK_MARKERS if t in vocab}
    extra: dict[str, Any] = {}
    options = list(job.get("option_probs") or [])
    sampling = dict(job["params"])
    if options:  # one free token; the probabilities of the single-token options among the top 20
        sampling.update(max_tokens=1, logprobs=20)
    elif job.get("choices"):
        extra["structured_outputs"] = StructuredOutputsParams(choice=list(job["choices"]))
    prompts = [render(tokenizer, row["messages"]) for row in job["rows"]]
    params = [SamplingParams(**sampling, seed=row["seed"], **extra) for row in job["rows"]]
    outputs = engine.generate(prompts, params, use_tqdm=False)
    replies = []
    for out in outputs:
        seq = out.outputs[0]
        if options:
            replies.append(option_probs(seq.logprobs[0], options))
            continue
        text = seq.text.strip()
        if set(seq.token_ids) & think_ids or any(m in text for m in THINK_MARKERS):
            text = ""
        replies.append(
            {
                "text": text,
                "finish": seq.finish_reason,
                "tokens": len(seq.token_ids),
                "prompt_tokens": len(out.prompt_token_ids),
            }
        )
    return replies


def option_probs(top: dict[int, Any], options: list[str]) -> dict[str, Any]:
    """Normalized probabilities of ``options`` from the first token's top logprobs (tokens matched after strip)."""
    mass = dict.fromkeys(options, 0.0)
    for entry in top.values():
        token = (entry.decoded_token or "").strip()
        if token in mass:
            mass[token] += math.exp(entry.logprob)
    total = sum(mass.values())
    probs = {o: (m / total if total else 1.0 / len(options)) for o, m in mass.items()}
    best = max(options, key=lambda o: probs[o])
    return {"text": best, "probs": probs, "option_mass": total, "finish": "length", "tokens": 1, "prompt_tokens": 0}


def serve(args: argparse.Namespace) -> None:
    tokenizer, engine = build(args)
    address = Path(args.socket)
    if address.exists():
        raise RuntimeError(f"Socket exists: {address}")

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            reply: Any
            try:
                job = json.loads(self.rfile.readline())
                if job["op"] == "info":
                    reply = {"model": args.model, "pid": os.getpid(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
                elif job["op"] == "end":
                    self.server.ended = True  # type: ignore[attr-defined]
                    reply = {"stopped": True}
                elif job["op"] == "generate":
                    if job["model"] != args.model:
                        raise ValueError(f"Worker serves {args.model}, not {job['model']}")
                    reply = generate(tokenizer, engine, job)
                else:
                    raise ValueError(f"Unknown op {job['op']}")
            except Exception:  # engine errors go back to the controller, which raises them
                reply = {"error": traceback.format_exc()}
            self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())

    with socketserver.UnixStreamServer(str(address), Handler) as server:
        server.ended = False  # type: ignore[attr-defined]
        try:
            while not server.ended:  # type: ignore[attr-defined]
                server.handle_request()
        finally:
            address.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    args = parser.parse_args()
    args.model = os.path.realpath(args.model)
    serve(args)


if __name__ == "__main__":
    main()
