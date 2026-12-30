"""Read-only tests for the new encoder and repair rules on the public pilot."""

from argparse import ArgumentParser

from . import entry_domain as view
from . import entry_generate as stage
from . import entry_order as slots
from . import entry_repair as edits
from . import retention as d
from .freeze import hashof


def model_test(b):
    import torch

    backend, _spec, hardware = d.prepare(b, "cpu")
    pair = d.rows("dev")[0]
    mem = d.inventory(pair, d.native().rb)
    saved = backend.encode(mem)
    branch = pair["H0"]
    prior = backend.encode("not listed")
    with torch.inference_mode():
        cache, _proof = stage.state.build(backend, branch["history_text"], mem, ("plain",))
    state = cache["plain"]
    n = state.get_seq_length()
    for q in branch["questions"]:
        prompt = view.render(pair, q)
        output = edits.repair(backend, cache, saved, prompt, dict(plain=prior))
        wide, narrow = view.domain(mem, prompt)
        for key, values in zip(("plain-any", "plain-field"), (wide, narrow), strict=True):
            item = output[key]
            assert view.decode(backend.tokenizer, item["tokens"]) in values
            assert item["eligible"] == len(values)
            assert item["work"] > 0
        # A supported success is protected regardless of field masking.
        found = backend.encode(narrow[0])
        kept = edits.repair(backend, None, saved, prompt, dict(plain=found))
        assert all(v["tokens"] == found and v["work"] == 0 for v in kept.values())
        assert state.get_seq_length() == n
        print("checked", q["relation"], hashof(output), flush=True)
    print(b, "Validated four decodes and four protected tests", hardware, flush=True)


def inventory():

    from transformers import AutoTokenizer

    from .sample import model

    stage.dry()
    for b in (4, 8):
        tok = AutoTokenizer.from_pretrained(model(b), local_files_only=True)
        for part in ("dev", "B", "nat"):
            dig = slots.audit(part, tok, stage.WRITERS)
            result = view.coverage(part, tok)
            assert result["outside"] == result["absent"] == 0
            print("TRACE", part, b, dig, result["stamp"])
    print("Writer and recovery checks passed.")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("test", choices=("inputs", "4", "8"))
    a = p.parse_args()
    if a.test == "inputs":
        inventory()
    else:
        model_test(int(a.test))
