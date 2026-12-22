"""Loss-mask audit before LoRA SFT (runs in the patient-rsi-sft environment, inside scripts/sft_train.sh).

For every training row (system, the history as alternating user/assistant turns, then the reply) LlamaFactory's
encoding must equal the inference input exactly: prompt ids are those of the Qwen3 chat template with thinking
disabled (ending in the empty thinking block, as the vLLM worker renders them), and labels supervise only the last
reply plus the end-of-turn tokens. Any mismatch or truncation stops the run.
"""

import json
import sys
from pathlib import Path

import yaml
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from transformers import AutoTokenizer

THINK_PREFIX = "<think>\n\n</think>\n\n"


def audit(attempt: Path) -> dict[str, int]:
    args = yaml.safe_load((attempt / "train_args.yaml").read_text())
    rows = json.loads((attempt / "data" / "train.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args["model_name_or_path"])
    data_args = DataArguments(
        template=args["template"],
        enable_thinking=args["enable_thinking"],
        cutoff_len=args["cutoff_len"],
        train_on_prompt=False,
        mask_history=True,
    )
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    processor = SupervisedDatasetProcessor(template, tokenizer, None, data_args)
    supervised = 0
    for i, row in enumerate(rows):
        system, *turns, answer = row["messages"]
        ids, labels = processor._encode_data_example(turns, [answer], system["content"], None, [], [], [])
        prefix = tokenizer.apply_chat_template(
            [system, *turns], tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(prefix, "input_ids"):
            prefix = prefix["input_ids"]
        if not tokenizer.decode(prefix).endswith(THINK_PREFIX):
            raise ValueError(f"row {i}: prompt does not end with the empty thinking block")
        expected = tokenizer.encode(answer["content"] + "<|im_end|>\n", add_special_tokens=False)
        if ids != list(prefix) + expected:
            raise ValueError(f"row {i}: training input differs from the inference input, or was truncated")
        if labels != [-100] * len(prefix) + expected:
            raise ValueError(f"row {i}: loss mask must cover exactly the reply")
        supervised += len(expected)
    return {"rows": len(rows), "supervised_tokens": supervised}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = audit(folder)
    (folder / "mask_audit.json").write_text(json.dumps(result, indent=1) + "\n")
    print("mask audit passed", result, flush=True)
