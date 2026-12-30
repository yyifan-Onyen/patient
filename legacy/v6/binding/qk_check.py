"""Check gathered query-key scores against full attention before softmax."""

import argparse
import math

import numpy as np

from .qk_read import Observer, documents, encoding


def run(b):
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    engine = Observer(b, "cpu")
    docs = documents("train", "main")[4:6]
    tok = engine.tok
    cache = []
    captures = []

    def receive_queries(_module, _arg, output):
        cache.append(output.transpose(1, 2))

    def receive_keys(_module, _arg, output):
        q0 = cache.pop()
        k0 = output.transpose(1, 2)
        q1, k1 = apply_rotary_pos_emb(q0, k0, engine.cos, engine.sin)
        x = []
        for q, k in [(q0, k0), (q1, k1)]:
            scores = torch.matmul(q[:, :, -1:].float(), repeat_kv(k, 4).float().transpose(2, 3))
            x.append(scores.squeeze(2).cpu().numpy() / math.sqrt(128))
        captures.append(np.stack(x, axis=1))

    hooks = []
    for layer in engine.layers:
        hooks.extend(
            [
                layer.self_attn.q_norm.register_forward_hook(receive_queries),
                layer.self_attn.k_norm.register_forward_hook(receive_keys),
            ]
        )
    batch = 4
    expected_widths = [len(s) // 128 for x in docs for s, _ in encoding(tok, x)]
    while len(set(expected_widths)) != 1:
        docs = docs[:1]
        expected_widths = [len(s) // 128 for x in docs for s, _ in encoding(tok, x)]
        assert len(set(expected_widths)) == 1
    features = engine.run(docs, batch)
    assert len(captures) == 36
    seq = [x for doc in docs for x in encoding(tok, doc)]
    idx = sorted(range(len(seq)), key=lambda j: len(seq[j][0]))
    full = np.stack(captures, axis=0)
    expected = []
    for j, (s, positions) in enumerate(seq):
        p = np.asarray(positions) + full.shape[-1] - len(s)
        expected.append(full[:, idx.index(j)].transpose(3, 1, 0, 2)[p])
    expected = np.concatenate([np.stack(k, axis=1) for k in zip(expected[::2], expected[1::2], strict=True)])
    assert expected.shape == features.shape
    diff = np.abs(features.astype(np.float32) - expected)
    assert np.allclose(features, expected, rtol=6e-4, atol=2e-5), np.max(diff)
    print("full products verified", b, features.shape, "max difference after serialization", float(np.max(diff)))
    for h in hooks:
        h.remove()
    for h in engine.hooks:
        h.remove()
    print(
        "no remaining hooks",
        all(not x.self_attn.q_norm._forward_hooks and not x.self_attn.k_norm._forward_hooks for x in engine.layers),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("b", choices=(4, 8), type=int)
    run(parser.parse_args().b)
