"""Recover step credit from the longest successful trajectory in each task group.

The input is a verl batch after the invalid-action penalty and before advantage
estimation. The success test uses the sum of these step returns. Matching
follows the incoming batch order, which can differ from temporal order when
the trainer balances batches. Filtered rows keep their original rewards.
"""
from __future__ import annotations

import logging
import os
import pickle
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch

from .matcher import PairwiseSCPO

logger = logging.getLogger(__name__)


class Scorer(Protocol):
    def score_matrix(self, a: Sequence[str], b: Sequence[str]) -> np.ndarray:
        """Return an (len(a), len(b)) matrix of similarities in [0, 1]."""
        ...


@dataclass
class SCPOConfig:
    enable: bool = True
    threshold: float = 0.6           # KMP hard-match threshold (sigmoid space)
    soft_base: float = 0.4           # below this, contributes 0 step reward
    aux_weight: float = 0.5          # multiplier for the SCPO step reward
    success_threshold: float = 0.0   # sum of step returns > this counts as "success"
    reference_strategy: str = "longest_success"  # or "first_success"
    max_pairs_per_step: int = 16384  # safety cap; skip oversized trajectory pairs
    apply_to: str = "wrong_only"     # "wrong_only" | "all_non_reference"
    # v2 strict-prefix scoring: each pattern position credited at most once.
    # Without this, repeated re-matches of the same pattern position (after
    # KMP backtrack) accumulate spurious aux reward — see PairwiseSCPO.match
    # docstring. Set False only for ablation against v1 behaviour.
    strict_prefix: bool = True
    # Filter degenerate observations (invalid actions producing "Nothing
    # happens." dominate the SCPO signal otherwise — wrong trajectories with
    # repeated invalid actions get matched against reference's invalid steps
    # and accumulate huge spurious aux rewards).
    filter_invalid_actions: bool = True
    obs_blacklist: Tuple[str, ...] = (
        "Nothing happens.",
        "Nothing happens",
        "",
    )
    # Combine the model's action text with the observation for richer
    # similarity scoring: ``f"{action}\n=> {obs}"``. Without this the matcher
    # only sees observations and cannot distinguish two trajectories that
    # happen to traverse the same room.
    use_action_obs: bool = True
    # Debug dump: when set, write per-step rollout dumps for offline analysis.
    dump_dir: Optional[str] = None
    dump_max_steps: int = 5          # stop dumping after this many invocations
    sweep_thresholds: Tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


_DUMP_COUNTER = {"n": 0}


def _episode_returns(step_rewards: torch.Tensor, traj_uids: np.ndarray) -> Dict[Any, float]:
    """Sum of rewards per trajectory uid."""
    s = step_rewards.detach().cpu().numpy()
    out: Dict[Any, float] = {}
    for uid in np.unique(traj_uids):
        mask = traj_uids == uid
        out[uid] = float(s[mask].sum())
    return out


def _trajectory_indices(traj_uids: np.ndarray) -> Dict[Any, np.ndarray]:
    """Map traj_uid -> array of row indices (preserving batch order)."""
    out: Dict[Any, np.ndarray] = {}
    for uid in np.unique(traj_uids):
        out[uid] = np.where(traj_uids == uid)[0]
    return out


def _select_reference(
    success_uids: List[Any],
    traj_to_indices: Dict[Any, np.ndarray],
    strategy: str,
) -> Optional[Any]:
    if not success_uids:
        return None
    if strategy == "first_success":
        return success_uids[0]
    if strategy == "longest_success":
        return max(success_uids, key=lambda u: len(traj_to_indices[u]))
    raise ValueError(strategy)


_TOKENIZER_CACHE = {"tokenizer": None}


def _decode_responses(data, cfg) -> Optional[List[str]]:
    """Best-effort decode ``data.batch['responses']`` → list of action texts.

    Returns ``None`` if a tokenizer can't be loaded (then SCPO falls back to
    obs-only similarity).
    """
    if not cfg.use_action_obs:
        return None
    if "responses" not in data.batch.keys():
        return None
    if _TOKENIZER_CACHE["tokenizer"] is None:
        try:
            from transformers import AutoTokenizer
            # Prefer the policy tokenizer (Qwen) for action decoding.
            qwen_path = os.environ.get(
                "SCPO_POLICY_TOKENIZER_PATH",
                "Qwen/Qwen2.5-1.5B-Instruct",
            )
            _TOKENIZER_CACHE["tokenizer"] = AutoTokenizer.from_pretrained(qwen_path)
        except Exception as e:
            logger.warning("SCPO: tokenizer load failed (%s); falling back to obs-only.", e)
            _TOKENIZER_CACHE["tokenizer"] = False
            return None
    tok = _TOKENIZER_CACHE["tokenizer"]
    if tok is False:
        return None
    try:
        responses = data.batch["responses"]
        return tok.batch_decode(responses, skip_special_tokens=True)
    except Exception as e:
        logger.warning("SCPO: response decode failed (%s); using obs only.", e)
        return None


def apply_scpo_step_reward(
    data,                         # verl.DataProto (we avoid importing it here to keep this file standalone-importable)
    scorer: Scorer,
    cfg: SCPOConfig,
) -> Tuple[Any, Dict[str, float]]:
    """Augment ``data.batch['step_rewards']`` with SCPO-derived auxiliary rewards.

    Returns the (mutated) ``data`` and a metrics dict.
    """
    if not cfg.enable:
        return data, {"scpo/skipped": 1.0}

    if "step_rewards" not in data.batch.keys():
        logger.warning("SCPO: step_rewards not in batch; skipping (need GiGPO mode).")
        return data, {"scpo/skipped": 1.0}

    step_rewards: torch.Tensor = data.batch["step_rewards"]
    anchor_obs = np.asarray(data.non_tensor_batch["anchor_obs"])
    uids = np.asarray(data.non_tensor_batch["uid"])
    traj_uids = np.asarray(data.non_tensor_batch["traj_uid"])
    is_action_valid = data.non_tensor_batch.get("is_action_valid", None)
    if is_action_valid is not None:
        is_action_valid = np.asarray(is_action_valid).astype(np.float32).reshape(-1)

    # Build per-step text used by the scorer. When ``use_action_obs`` is on we
    # concatenate the policy's action with the resulting observation; otherwise
    # we fall back to observation-only.
    actions_text = _decode_responses(data, cfg)
    if actions_text is not None and len(actions_text) == len(anchor_obs):
        step_text = np.array([
            f"{a.strip()}\n=> {o}" for a, o in zip(actions_text, anchor_obs)
        ], dtype=object)
        used_action_obs = True
    else:
        step_text = np.asarray([str(o) for o in anchor_obs], dtype=object)
        used_action_obs = False

    # Mask: True = step participates in SCPO scoring.
    step_mask = np.ones(len(step_text), dtype=bool)
    if cfg.filter_invalid_actions and is_action_valid is not None:
        step_mask &= is_action_valid > 0.5
    if cfg.obs_blacklist:
        blacklist = set(s.strip() for s in cfg.obs_blacklist)
        for i, o in enumerate(anchor_obs):
            if str(o).strip() in blacklist:
                step_mask[i] = False

    matcher = PairwiseSCPO(
        threshold=cfg.threshold,
        soft_base=cfg.soft_base,
        strict_prefix=cfg.strict_prefix,
    )

    aux_increments = np.zeros(step_rewards.shape[0], dtype=np.float32)
    n_groups = 0
    n_groups_with_ref = 0
    n_wrong = 0
    n_pairs_total = 0
    sum_match_ratio = 0.0
    sum_match_count = 0
    sum_credited_steps = 0

    n_steps_skipped_filter = 0

    for ep_uid in np.unique(uids):
        n_groups += 1
        rows = np.where(uids == ep_uid)[0]
        sub_traj_uids = traj_uids[rows]
        sub_text = step_text[rows]
        sub_mask = step_mask[rows]

        traj_to_local = _trajectory_indices(sub_traj_uids)
        traj_returns = _episode_returns(step_rewards[rows], sub_traj_uids)

        success_uids = [u for u, r in traj_returns.items() if r > cfg.success_threshold]
        ref_uid = _select_reference(success_uids, traj_to_local, cfg.reference_strategy)
        if ref_uid is None:
            continue
        n_groups_with_ref += 1

        ref_local = traj_to_local[ref_uid]
        ref_keep_local = [i for i in ref_local if sub_mask[i]]
        if len(ref_keep_local) == 0:
            continue
        ref_text = list(sub_text[ref_keep_local])
        n_steps_skipped_filter += len(ref_local) - len(ref_keep_local)

        pattern_self_sim = scorer.score_matrix(ref_text, ref_text)
        n_pairs_total += pattern_self_sim.size

        for traj_uid, local_idx in traj_to_local.items():
            if traj_uid == ref_uid:
                continue
            if cfg.apply_to == "wrong_only" and traj_uid in success_uids:
                continue

            wrong_keep_local = [i for i in local_idx if sub_mask[i]]
            n_steps_skipped_filter += len(local_idx) - len(wrong_keep_local)
            if len(wrong_keep_local) == 0:
                continue

            wrong_text = list(sub_text[wrong_keep_local])
            n_pairs = len(ref_text) * len(wrong_text)
            if n_pairs > cfg.max_pairs_per_step:
                logger.warning(
                    "SCPO: group %s wrong-traj %s has %d pairs, exceeds cap %d; skipping",
                    ep_uid, traj_uid, n_pairs, cfg.max_pairs_per_step,
                )
                continue

            sim_matrix = scorer.score_matrix(ref_text, wrong_text)
            n_pairs_total += sim_matrix.size
            res = matcher.match(sim_matrix, pattern_self_sim=pattern_self_sim)

            # Map back: ``wrong_keep_local`` maps SCPO scoring positions to
            # local-indices. Filtered-out steps get 0 aux reward.
            global_keep = rows[wrong_keep_local]
            for k_score, k_global in enumerate(global_keep):
                aux_increments[k_global] += cfg.aux_weight * res.text_step_scores[k_score]

            n_wrong += 1
            sum_match_ratio += res.match_ratio
            sum_match_count += 1
            sum_credited_steps += res.n_credited_steps

    aux_t = torch.as_tensor(aux_increments, dtype=step_rewards.dtype, device=step_rewards.device)
    data.batch["step_rewards"] = step_rewards + aux_t

    metrics = {
        "scpo/groups_total": float(n_groups),
        "scpo/groups_with_reference": float(n_groups_with_ref),
        "scpo/wrong_trajectories": float(n_wrong),
        "scpo/pairs_scored": float(n_pairs_total),
        "scpo/avg_match_ratio": float(sum_match_ratio / max(sum_match_count, 1)),
        "scpo/aux_reward_mean": float(aux_increments.mean()),
        "scpo/aux_reward_max": float(aux_increments.max() if aux_increments.size else 0.0),
        "scpo/steps_filtered": float(n_steps_skipped_filter),
        "scpo/used_action_obs": 1.0 if used_action_obs else 0.0,
        "scpo/credited_steps_per_traj": float(sum_credited_steps / max(n_wrong, 1)),
        "scpo/strict_prefix": 1.0 if cfg.strict_prefix else 0.0,
    }

    # Optional debug dump: serialise the data SCPO saw for offline inspection.
    if cfg.dump_dir and _DUMP_COUNTER["n"] < cfg.dump_max_steps:
        os.makedirs(cfg.dump_dir, exist_ok=True)
        idx = _DUMP_COUNTER["n"]
        _DUMP_COUNTER["n"] += 1
        path = os.path.join(cfg.dump_dir, f"scpo_dump_{idx:04d}_{int(time.time())}.pkl")
        try:
            payload = {
                "anchor_obs": anchor_obs.tolist() if hasattr(anchor_obs, "tolist") else list(anchor_obs),
                "uids": uids.tolist() if hasattr(uids, "tolist") else list(uids),
                "traj_uids": traj_uids.tolist() if hasattr(traj_uids, "tolist") else list(traj_uids),
                "step_rewards_pre_aux": step_rewards.detach().cpu().numpy(),
                "aux_increments": aux_increments,
                "metrics": metrics,
                "cfg": {
                    "threshold": cfg.threshold, "soft_base": cfg.soft_base,
                    "aux_weight": cfg.aux_weight, "reference_strategy": cfg.reference_strategy,
                    "apply_to": cfg.apply_to,
                },
            }
            with open(path, "wb") as f:
                pickle.dump(payload, f)
            logger.info("SCPO: dumped batch %d to %s", idx, path)
        except Exception as e:
            logger.warning("SCPO: dump failed (%s)", e)

    return data, metrics
