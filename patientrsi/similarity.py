"""Reward of the Vanilla GRPO baseline: cosine similarity between a reply and the reference in BGE-M3."""

import torch

from .protocol import CONFIG


class Similarity:
    def __init__(self, device="cuda"):
        from transformers import AutoModel, AutoTokenizer

        path = CONFIG["models"]["bge_m3"]
        self.tok = AutoTokenizer.from_pretrained(path)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(path, dtype=dtype).to(device).eval()

    @torch.no_grad()
    def embed(self, texts):
        """Normalized dense vectors: the state of the first token, as in the model's own pooling settings."""
        batch = self.tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        state = self.model(**batch.to(self.model.device)).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(state, dim=-1)

    def __call__(self, replies, references):
        """One score per reply. An empty reply gets 0."""
        scores = (self.embed(replies) * self.embed(references)).sum(-1).tolist()
        return [s if r.strip() else 0.0 for s, r in zip(scores, replies, strict=True)]
