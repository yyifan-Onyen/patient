"""Local, independent item judgments on one anonymized text at a time."""

import argparse
import json
import os
import subprocess
from time import monotonic

from .assessment import identity
from .blind import FOLDER, JUDGES, output
from .freeze import attest, commit, hashof, load, models

MAXLEN = 1536
BATCH = 512


def prepare_tokens(reader):
    path = models()[reader]
    if reader == "olmo":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)

        def encode(text):
            msg = [dict(role="user", content=text)]
            rendered = tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
            return tok.encode(rendered, add_special_tokens=False)

        def symbol(c):
            return tok.encode(c, add_special_tokens=False)
    else:
        assert reader == "mistral"
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        tokenizer = MistralTokenizer.from_file(str(path / "tekken.json"))

        def encode(text):
            prompt = ChatCompletionRequest(messages=[UserMessage(content=text)])
            return tokenizer.encode_chat_completion(prompt).tokens

        def symbol(c):
            return tokenizer.instruct_tokenizer.tokenizer.encode(c, bos=False, eos=False)

    keys = [symbol(c) for c in "ABC"]
    assert all(len(x) == 1 for x in keys)
    assert len({x[0] for x in keys}) == 3
    return encode, [x[0] for x in keys]


def hardware():
    import torch

    card = os.environ["CUDA_VISIBLE_DEVICES"]
    assert card in ("4", "5", "6", "7")
    uid = subprocess.check_output(["nvidia-smi", "-i", card, "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    assert torch.cuda.device_count() == 1
    v = str(torch.cuda.get_device_properties(0).uuid)
    assert uid.strip().lower().removeprefix("gpu-") == v.lower().removeprefix("gpu-")
    return dict(gpu=card, uuid=uid.strip())


class Reader:
    def __init__(self, reader, check=False):
        assert reader in JUDGES
        self.reader = reader
        self.stamp = identity(str(attest(reader)))
        self.encode, self.allowed = prepare_tokens(reader)
        self.check = check
        if check:
            return
        self.location = hardware()
        from vllm import LLM

        extra = {}
        if reader == "mistral":
            extra = dict(
                config_format="mistral",
                load_format="mistral",
                tokenizer_mode="mistral",
                limit_mm_per_prompt={"image": 0},
            )
        self.model = LLM(
            model=str(models()[reader]),
            dtype="bfloat16",
            seed=404,
            gpu_memory_utilization=0.87,
            max_num_seqs=192,
            max_model_len=MAXLEN,
            disable_log_stats=True,
            generation_config="vllm",
            **extra,
        )

    def classify(self, texts):
        from vllm import SamplingParams

        opts = SamplingParams(temperature=0.0, max_tokens=1, allowed_token_ids=self.allowed, seed=404, detokenize=False)
        before = monotonic()
        result = self.model.generate([dict(prompt_token_ids=s) for s in texts], opts, use_tqdm=False)
        elapsed = (monotonic() - before) / len(texts)
        for item in result:
            v = item.outputs[0]
            assert len(v.token_ids) == 1
            code = "ABC"[self.allowed.index(v.token_ids[0])]
            yield dict(answer=code, token=v.token_ids[0], seconds=elapsed, length=len(item.prompt_token_ids))

    def rate(self, part, stage):
        doc = output(part, stage)
        raw = load(doc)
        assert raw["stage"] == stage and raw["phase"] == part and raw["code"] == identity("binding/blind.py")
        # Nothing from the alignment key reaches the model or its tokenizer.
        questions = raw.pop("questions")
        del raw
        items = list(questions.items())
        assert items and all(hashof(q) == h for h, q in items)
        if self.check:
            lengths = [len(self.encode(q)) for k, q in items]
            print(self.reader, part, stage, len(items), max(lengths), flush=True)
            assert max(lengths) + 1 <= MAXLEN
            return
        base = FOLDER / part / self.reader / stage
        spec = base.with_suffix(".json")
        target = base.with_suffix(".jsonl")
        receipt = base.with_suffix(".done")
        record = dict(
            inputs=identity(str(doc)),
            model=self.stamp,
            phase=part,
            stage=stage,
            implementation=identity(__file__),
            reviewer=self.reader,
            count=len(items),
            allowed=self.allowed,
            location=self.location,
            decoding="greedy one token",
            batch=BATCH,
        )
        commit(spec, record)
        partfile = target.with_suffix(".part")

        def check(path):
            n = 0
            with path.open() as stream:
                for j, line in enumerate(stream):
                    x = json.loads(line)
                    assert x["qid"] == items[j][0] and x["answer"] in ("A", "B", "C")
                    n += 1
            return n

        if not target.exists():
            n = check(partfile) if partfile.exists() else 0
            assert n % BATCH == 0 or n == len(items)
            with partfile.open("a") as stream:
                for j in range(n, len(items), BATCH):
                    cohort = items[j : j + BATCH]
                    texts = [self.encode(q) for h, q in cohort]
                    assert max(map(len, texts)) + 1 <= MAXLEN
                    for (h, _), r in zip(cohort, self.classify(texts), strict=True):
                        print(json.dumps(r | dict(qid=h)), file=stream)
                    stream.flush()
                    print(self.reader, part, stage, j + len(texts), len(items), flush=True)
            partfile.rename(target)
        assert check(target) == len(items)
        commit(receipt, dict(spec=hashof(record), outputs=identity(str(target))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=JUDGES)
    p.add_argument("batches", nargs="+", help="Each batch has the form dev/controls or test/sources.")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    reviewer = Reader(a.name, a.check)
    for group in a.batches:
        part, stage = group.split("/")
        assert part in ("dev", "test") and stage in ("controls", "sources", "answers")
        reviewer.rate(part, stage)
