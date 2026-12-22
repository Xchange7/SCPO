"""Score every pair of steps with sigmoid(BGE-Reranker-v2-m3 logits)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class RerankerConfig:
    model_path: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cuda"
    dtype: str = "bfloat16"  # bf16 inference; A800 supports it natively
    max_length: int = 256
    batch_size: int = 256


class RerankerScorer:
    """Pairwise step-similarity scorer backed by BGE-Reranker-v2-m3."""

    def __init__(self, cfg: RerankerConfig | None = None):
        self.cfg = cfg or RerankerConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_path)
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[self.cfg.dtype]
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.cfg.model_path,
            torch_dtype=dtype,
        ).to(self.cfg.device).eval()

    @torch.no_grad()
    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Score a flat list of (a, b) pairs. Returns float32 ndarray of shape (len(pairs),) in [0,1]."""
        if not pairs:
            return np.zeros(0, dtype=np.float32)

        out = np.empty(len(pairs), dtype=np.float32)
        bs = self.cfg.batch_size
        for start in range(0, len(pairs), bs):
            chunk = pairs[start : start + bs]
            inputs = self.tokenizer(
                [a for a, _ in chunk],
                [b for _, b in chunk],
                padding=True,
                truncation=True,
                max_length=self.cfg.max_length,
                return_tensors="pt",
            ).to(self.cfg.device)
            logits = self.model(**inputs).logits.squeeze(-1).float()
            probs = torch.sigmoid(logits).cpu().numpy()
            out[start : start + len(chunk)] = probs
        return out

    def score_matrix(self, a: Sequence[str], b: Sequence[str]) -> np.ndarray:
        """Compute the full N x M similarity matrix between two step sequences."""
        if not a or not b:
            return np.zeros((len(a), len(b)), dtype=np.float32)
        flat = [(a[i], b[j]) for i in range(len(a)) for j in range(len(b))]
        scores = self.score_pairs(flat)
        return scores.reshape(len(a), len(b))
