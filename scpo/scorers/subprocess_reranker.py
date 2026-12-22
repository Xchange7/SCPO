"""Run the frozen reranker in a spawned subprocess.

Ray can hide CUDA devices from the CPU-only TaskRunner. The child sets
CUDA_VISIBLE_DEVICES before loading the model. Choose an allocated GPU with
enough free memory, since Ray does not reserve space for this subprocess.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SubprocessRerankerConfig:
    model_path: str = "BAAI/bge-reranker-v2-m3"
    cuda_device: str = "0"          # which physical GPU the child should use
    dtype: str = "bfloat16"
    max_length: int = 128           # short ALFWorld step text — 128 is plenty
    batch_size: int = 256
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 300.0


def _child_main(cfg: SubprocessRerankerConfig, req_q: mp.Queue, resp_q: mp.Queue) -> None:
    """Runs in the spawned child process. Sets up CUDA before importing torch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg.cuda_device
    # Defensive: clear flags Ray may have set, so xformers/flash_attn don't break.
    for var in ("CUDA_DEVICE_ORDER",):
        os.environ.setdefault(var, "PCI_BUS_ID")

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not torch.cuda.is_available():
            resp_q.put(("ready", False, "torch.cuda.is_available() == False even after override"))
            return

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg.dtype]
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_path, torch_dtype=dtype
        ).to("cuda:0").eval()

        resp_q.put(("ready", True, None))
    except Exception as e:
        resp_q.put(("ready", False, repr(e)))
        return

    # Main request loop.
    while True:
        try:
            msg = req_q.get()
        except (EOFError, KeyboardInterrupt):
            return
        if msg is None:
            return  # shutdown sentinel

        kind = msg[0]
        try:
            if kind == "score_matrix":
                _, a, b = msg
                if not a or not b:
                    resp_q.put(("ok", np.zeros((len(a), len(b)), dtype=np.float32)))
                    continue
                pairs_a = [a[i] for i in range(len(a)) for _ in range(len(b))]
                pairs_b = [b[j] for _ in range(len(a)) for j in range(len(b))]
                out = np.empty(len(pairs_a), dtype=np.float32)
                bs = cfg.batch_size
                with torch.no_grad():
                    for start in range(0, len(pairs_a), bs):
                        chunk_a = pairs_a[start : start + bs]
                        chunk_b = pairs_b[start : start + bs]
                        inputs = tokenizer(
                            chunk_a, chunk_b,
                            padding=True, truncation=True,
                            max_length=cfg.max_length, return_tensors="pt",
                        ).to("cuda:0")
                        logits = model(**inputs).logits.squeeze(-1).float()
                        probs = torch.sigmoid(logits).cpu().numpy()
                        out[start : start + len(chunk_a)] = probs
                resp_q.put(("ok", out.reshape(len(a), len(b))))
            else:
                resp_q.put(("error", f"unknown kind {kind!r}"))
        except Exception as e:
            resp_q.put(("error", repr(e)))


class SubprocessRerankerScorer:
    """Drop-in replacement for RerankerScorer/DifflibScorer.

    Spawns the child on construction. ``score_matrix(a, b)`` sends a request and
    blocks until the child returns. Failures escalate to ``RuntimeError``.
    """

    def __init__(self, cfg: SubprocessRerankerConfig | None = None):
        self.cfg = cfg or SubprocessRerankerConfig()
        ctx = mp.get_context("spawn")
        self._req_q: mp.Queue = ctx.Queue()
        self._resp_q: mp.Queue = ctx.Queue()
        self._proc: mp.Process = ctx.Process(
            target=_child_main, args=(self.cfg, self._req_q, self._resp_q), daemon=True,
        )
        self._proc.start()

        # Wait for the child to confirm it loaded the model on GPU.
        deadline = time.time() + self.cfg.startup_timeout_s
        while time.time() < deadline:
            try:
                tag, ok, err = self._resp_q.get(timeout=1.0)
            except queue.Empty:
                if not self._proc.is_alive():
                    raise RuntimeError("Reranker subprocess died before becoming ready.")
                continue
            if tag != "ready":
                raise RuntimeError(f"Unexpected handshake message: {tag}")
            if not ok:
                raise RuntimeError(f"Reranker child failed to start: {err}")
            return
        raise RuntimeError("Reranker subprocess startup timeout.")

    def score_matrix(self, a: Sequence[str], b: Sequence[str]) -> np.ndarray:
        if not self._proc.is_alive():
            raise RuntimeError("Reranker subprocess is no longer running.")
        self._req_q.put(("score_matrix", list(a), list(b)))
        try:
            tag, payload = self._resp_q.get(timeout=self.cfg.request_timeout_s)
        except queue.Empty:
            raise RuntimeError("Reranker subprocess request timed out.")
        if tag == "ok":
            return payload
        raise RuntimeError(f"Reranker subprocess error: {payload}")

    def shutdown(self) -> None:
        try:
            self._req_q.put(None)
            self._proc.join(timeout=10.0)
        except Exception:
            pass
        if self._proc.is_alive():
            self._proc.terminate()
