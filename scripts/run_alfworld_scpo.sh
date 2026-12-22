#!/usr/bin/env bash
set -euo pipefail

benchmark=alfworld
SEED=${SEED:-0}
export ALFWORLD_DATA=${ALFWORLD_DATA:-"$HOME/.cache/alfworld"}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export SCPO_AUX_WEIGHT=${SCPO_AUX_WEIGHT:-0.5}
export SCPO_SUCCESS_THRESHOLD=${SCPO_SUCCESS_THRESHOLD:-0.0}

benchmark_args=(
    data.max_prompt_length=2048
    actor_rollout_ref.actor.ppo_mini_batch_size=256
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32
    env.env_name=alfworld/AlfredTWEnv
    env.max_steps=50
    trainer.project_name=SCPO_ALFWorld
    trainer.experiment_name="scpo_qwen2.5_1.5b_seed${SEED}"
)

source "$(dirname "${BASH_SOURCE[0]}")/train.sh"
