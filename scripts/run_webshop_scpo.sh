#!/usr/bin/env bash
set -euo pipefail

benchmark=webshop
SEED=${SEED:-0}
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export SCPO_AUX_WEIGHT=${SCPO_AUX_WEIGHT:-1.0}
export SCPO_SUCCESS_THRESHOLD=${SCPO_SUCCESS_THRESHOLD:-9.0}
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export JAVA_HOME=${JAVA_HOME:-$CONDA_PREFIX}
fi

benchmark_args=(
    data.max_prompt_length=4096
    actor_rollout_ref.actor.ppo_mini_batch_size=64
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
    env.env_name=Webshop
    env.max_steps=15
    trainer.project_name=SCPO_WebShop
    trainer.experiment_name="scpo_webshop_qwen2.5_1.5b_seed${SEED}"
)

source "$(dirname "${BASH_SOURCE[0]}")/train.sh"
