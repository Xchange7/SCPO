"""CPU string similarity for checking the hook without loading a cross-encoder."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Sequence

import numpy as np


@dataclass
class DifflibConfig:
    pass


class DifflibScorer:
    """SequenceMatcher.ratio() score matrix. CPU-only, no model dependency."""

    def __init__(self, cfg: DifflibConfig | None = None):
        self.cfg = cfg or DifflibConfig()

    def score_matrix(self, a: Sequence[str], b: Sequence[str]) -> np.ndarray:
        if not a or not b:
            return np.zeros((len(a), len(b)), dtype=np.float32)
        m = np.empty((len(a), len(b)), dtype=np.float32)
        sm = SequenceMatcher(autojunk=False)
        for i, ai in enumerate(a):
            sm.set_seq1(ai)
            for j, bj in enumerate(b):
                sm.set_seq2(bj)
                m[i, j] = sm.ratio()
        return m
