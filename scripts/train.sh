#!/usr/bin/env bash
# Shared GiGPO launch settings. Sourced by the two benchmark scripts.
set -euo pipefail

ENGINE=${1:-vllm}
if (( $# )); then shift; fi

SCPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERL_AGENT_DIR=${VERL_AGENT_DIR:-"$SCPO_DIR/../verl-agent"}
QWEN_PATH=${QWEN_PATH:-Qwen/Qwen2.5-1.5B-Instruct}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCPO_DIR/outputs/${benchmark}_seed${SEED}"}
ROLLOUT_DIR=${ROLLOUT_DIR:-"$OUTPUT_DIR/rollouts"}
export SCPO_DUMP_DIR=${SCPO_DUMP_DIR:-"$OUTPUT_DIR/scpo_dumps"}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SCPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

export SCPO_ENABLE=${SCPO_ENABLE:-1}
export SCPO_SCORER=${SCPO_SCORER:-reranker_subprocess}
export SCPO_RERANKER_PATH=${SCPO_RERANKER_PATH:-BAAI/bge-reranker-v2-m3}
export SCPO_POLICY_TOKENIZER_PATH=${SCPO_POLICY_TOKENIZER_PATH:-$QWEN_PATH}
export SCPO_THRESHOLD=${SCPO_THRESHOLD:-0.6}
export SCPO_SOFT_BASE=${SCPO_SOFT_BASE:-0.4}
export SCPO_STRICT_PREFIX=${SCPO_STRICT_PREFIX:-1}
export SCPO_DUMP_MAX_STEPS=${SCPO_DUMP_MAX_STEPS:-5}

cd "$VERL_AGENT_DIR"
if [[ "$SCPO_ENABLE" == 1 ]] && ! grep -q 'install_scpo_hook' verl/trainer/main_ppo.py; then
    echo "The SCPO hook is missing from verl-agent. Follow docs/ENVIRONMENT.md to apply the patch." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR" "$ROLLOUT_DIR" "$SCPO_DUMP_DIR"

num_cpus_per_env_worker=${NUM_CPUS_PER_ENV_WORKER:-0.1}
train_data_size=${TRAIN_DATA_SIZE:-16}
val_data_size=${VAL_DATA_SIZE:-128}
group_size=${GROUP_SIZE:-8}
mode=${GIGPO_MODE:-mean_std_norm}

python3 -m examples.data_preprocess.prepare \
    --mode text \
    --train_data_size "$train_data_size" \
    --val_data_size "$val_data_size"

python3 -m verl.trainer.main_ppo \
    "${benchmark_args[@]}" \
    algorithm.adv_estimator=gigpo \
    data.train_files="$HOME/data/verl-agent/text/train.parquet" \
    data.val_files="$HOME/data/verl-agent/text/test.parquet" \
    data.train_batch_size="$train_data_size" \
    data.val_batch_size="$val_data_size" \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$QWEN_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name="$ENGINE" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode="$mode" \
    env.seed="$SEED" \
    env.rollout.n="$group_size" \
    env.resources_per_worker.num_cpus="$num_cpus_per_env_worker" \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
    "trainer.logger=['console']" \
    trainer.default_local_dir="$OUTPUT_DIR/checkpoints" \
    trainer.rollout_data_dir="$ROLLOUT_DIR" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.total_epochs=150 \
    trainer.val_before_train=True "$@"
