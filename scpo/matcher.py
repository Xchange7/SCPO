"""Match a failed rollout to a successful reference using pairwise similarities.

The KMP cursor can backtrack. With strict prefix matching, only advances
beyond the longest prefix seen so far earn credit. This caps the number of
credited steps at the length of the reference. The repeated-credit ablation
rewards every advance, including visits to previously matched positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class StepKMPResult:
    match_length: int
    match_ratio: float
    pattern_length: int
    text_length: int
    text_step_scores: List[float] = field(default_factory=list)  # one per text step
    similarity_at_match: List[float] = field(default_factory=list)
    mismatch_point: int = -1
    # Number of failed steps credited.
    # With strict_prefix=True this is bounded by pattern_length.
    n_credited_steps: int = 0


class PairwiseSCPO:
    """SCPO over a pre-computed similarity matrix.

    Args:
        threshold: hard match threshold; ``sim >= threshold`` is a "match" event.
        soft_base: soft-score baseline; ``sim`` below this contributes 0.
                   Soft score = ``max(0, (sim - soft_base) / (1 - soft_base))``.
        strict_prefix: if ``True`` (default), each pattern
                       position can earn a score at most once — score is
                       only written when the post-advance ``j`` is strictly
                       greater than the historical max. If ``False``, every advance earns
                       credit (the repeated-credit ablation).
    """

    def __init__(
        self,
        threshold: float = 0.6,
        soft_base: float = 0.4,
        strict_prefix: bool = True,
    ):
        if not 0.0 < threshold <= 1.0:
            raise ValueError(threshold)
        if not 0.0 <= soft_base < 1.0:
            raise ValueError(soft_base)
        self.threshold = threshold
        self.soft_base = soft_base
        self.strict_prefix = strict_prefix

    def _soft(self, sim: float) -> float:
        if sim <= self.soft_base:
            return 0.0
        return (sim - self.soft_base) / (1.0 - self.soft_base)

    def _build_next(self, pattern_self_sim: np.ndarray) -> np.ndarray:
        """Build KMP next table from pattern self-similarity matrix (m x m)."""
        m = pattern_self_sim.shape[0]
        nxt = np.full(m, -1, dtype=np.int64)
        if m <= 1:
            return nxt
        k = -1
        for i in range(1, m):
            while k >= 0 and pattern_self_sim[k + 1, i] < self.threshold:
                k = int(nxt[k])
            if pattern_self_sim[k + 1, i] >= self.threshold:
                k += 1
            nxt[i] = k
        return nxt

    def match(self, sim_matrix: np.ndarray, pattern_self_sim: np.ndarray | None = None) -> StepKMPResult:
        """Run KMP. ``sim_matrix`` is shape (pattern_len, text_len)."""
        if sim_matrix.ndim != 2:
            raise ValueError(sim_matrix.shape)
        m, n = sim_matrix.shape
        if m == 0 or n == 0:
            return StepKMPResult(0, 0.0, m, n, [0.0] * n)

        if pattern_self_sim is None:
            # If not provided, fall back to identity-style next table (no skip).
            # Caller can pass a real pattern x pattern matrix for proper KMP.
            pattern_self_sim = np.eye(m, dtype=np.float32)
        nxt = self._build_next(pattern_self_sim)

        text_step_scores = [0.0] * n
        sims_at_match: List[float] = []
        j = -1
        max_j = -1
        mismatch_point = -1
        n_credited = 0

        for i in range(n):
            sim = float(sim_matrix[j + 1, i])
            while j >= 0 and sim < self.threshold:
                j = int(nxt[j])
                if j >= 0:
                    sim = float(sim_matrix[j + 1, i])
            if sim >= self.threshold:
                j += 1
                if (not self.strict_prefix) or (j > max_j):
                    text_step_scores[i] = self._soft(sim)
                    sims_at_match.append(sim)
                    n_credited += 1
                if j > max_j:
                    max_j = j
                if j == m - 1:
                    break
            else:
                if mismatch_point == -1 and max_j >= 0:
                    mismatch_point = i

        match_length = max_j + 1
        return StepKMPResult(
            match_length=match_length,
            match_ratio=match_length / m if m > 0 else 0.0,
            pattern_length=m,
            text_length=n,
            text_step_scores=text_step_scores,
            similarity_at_match=sims_at_match,
            mismatch_point=mismatch_point,
            n_credited_steps=n_credited,
        )
