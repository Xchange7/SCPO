"""Install SCPO after the invalid-action penalty inside the verl Ray actor."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)
_INSTALLED = False


def _make_scorer(kind: str, model_path: str | None):
    if kind == "difflib":
        from .scorers.text import DifflibScorer

        return DifflibScorer()

    settings = dict(
        model_path=model_path
        or os.getenv("SCPO_RERANKER_PATH", "BAAI/bge-reranker-v2-m3"),
        dtype=os.getenv("SCPO_RERANKER_DTYPE", "bfloat16"),
        batch_size=int(os.getenv("SCPO_RERANKER_BATCH_SIZE", "256")),
    )
    if settings["batch_size"] < 1:
        raise ValueError("SCPO_RERANKER_BATCH_SIZE must be positive")
    if kind == "reranker":
        from .scorers.reranker import RerankerConfig, RerankerScorer

        return RerankerScorer(RerankerConfig(**settings))
    if kind == "reranker_subprocess":
        from .scorers.subprocess_reranker import (
            SubprocessRerankerConfig,
            SubprocessRerankerScorer,
        )

        cfg = SubprocessRerankerConfig(
            cuda_device=os.getenv("SCPO_CUDA_DEVICE", "0"), **settings
        )
        return SubprocessRerankerScorer(cfg)
    raise ValueError(f"Unknown SCPO_SCORER={kind!r}")


def install_scpo_hook(
    model_path: str | None = None,
    aux_weight: float = 0.5,
    threshold: float = 0.6,
    soft_base: float = 0.4,
    enable: bool | None = None,
) -> None:
    """Install once per actor. An explicitly enabled run must load its scorer."""
    global _INSTALLED
    if enable is None:
        enable = os.getenv("SCPO_ENABLE", "0") == "1"
    if _INSTALLED or not enable:
        return

    import verl.trainer.ppo.ray_trainer as rt

    from .rewards import SCPOConfig, apply_scpo_step_reward

    cfg = SCPOConfig(
        threshold=float(os.getenv("SCPO_THRESHOLD", threshold)),
        soft_base=float(os.getenv("SCPO_SOFT_BASE", soft_base)),
        aux_weight=float(os.getenv("SCPO_AUX_WEIGHT", aux_weight)),
        success_threshold=float(os.getenv("SCPO_SUCCESS_THRESHOLD", "0.0")),
        strict_prefix=os.getenv("SCPO_STRICT_PREFIX", "1") == "1",
        dump_dir=os.getenv("SCPO_DUMP_DIR") or None,
        dump_max_steps=int(os.getenv("SCPO_DUMP_MAX_STEPS", "5")),
    )
    kind = os.getenv("SCPO_SCORER", "difflib")
    scorer = _make_scorer(kind, model_path)
    original = rt.apply_invalid_action_penalty

    def patched(data, invalid_action_penalty_coef):
        data, metrics = original(data, invalid_action_penalty_coef)
        data, scpo_metrics = apply_scpo_step_reward(data, scorer, cfg)
        metrics.update(scpo_metrics)
        return data, metrics

    rt.apply_invalid_action_penalty = patched
    _INSTALLED = True
    logger.info(
        "SCPO enabled (scorer=%s, weight=%g, threshold=%g)",
        kind,
        cfg.aux_weight,
        cfg.threshold,
    )
