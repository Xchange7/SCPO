# Training and ablations

[Launch commands](../README.md#training) · [Environment setup](ENVIRONMENT.md) · [Launcher scripts](../scripts/)

## Training settings

The [shared launcher](../scripts/train.sh) runs 150 iterations with 16 tasks per batch and 8 rollouts per task. Every 5 steps, it evaluates on 128 episodes and saves a checkpoint. ALFWorld uses `valid_seen`.

The paper uses environment seeds 0, 1 and 2. With `trainer.balance_batch=True`, SCPO matches steps in the order produced by verl-agent’s sequence-length balancing ([Appendix B.2](https://arxiv.org/pdf/2606.25852#page=13)).

| Parameter | ALFWorld | WebShop |
|:---|---:|---:|
| Episode length limit | 50 | 15 |
| Auxiliary weight (`SCPO_AUX_WEIGHT`) | 0.5 | 1.0 |
| Success threshold (`SCPO_SUCCESS_THRESHOLD`) | 0.0 | 9.0 |
| Match threshold (`SCPO_THRESHOLD`) | 0.6 | 0.6 |
| Soft base (`SCPO_SOFT_BASE`) | 0.4 | 0.4 |

Both use a learning rate of `1e-6`, discount of `0.95`, KL coefficient of `0.01` and a response limit of 512 tokens.

### Launcher and paper settings

For the 1.5B model, [Table 3](https://arxiv.org/pdf/2606.25852#page=12) lists the training parameters and [Table 4](https://arxiv.org/pdf/2606.25852#page=13) lists the reranker settings.

| Parameter | ALFWorld launcher | WebShop launcher | Paper (1.5B) |
|:---|---:|---:|---:|
| Reranker precision | BF16 | BF16 | FP16 |
| Pairs per forward pass | 256 | 256 | 64 |
| Maximum prompt tokens | 2048 | 4096 | 2048 |
| PPO mini-batch | 256 | 64 | 256 |
| PPO micro-batch per GPU | 32 | 8 | 32 |

Both launchers run BGE in a separate process (`SCPO_SCORER=reranker_subprocess`). To use the paper settings, set the reranker options before launch and pass any Hydra overrides after `vllm`.

```bash
# Reranker settings from Table 4
export SCPO_RERANKER_DTYPE=float16
export SCPO_RERANKER_BATCH_SIZE=64

# WebShop with the prompt and batch sizes from Table 3
OUTPUT_DIR="$PWD/outputs/webshop_table3_seed0" bash scripts/run_webshop_scpo.sh vllm \
  data.max_prompt_length=2048 \
  actor_rollout_ref.actor.ppo_mini_batch_size=256 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32
```

## Compare variants

Use a separate `OUTPUT_DIR` for each run so the trainer resumes from the intended checkpoint. The same overrides work with the WebShop launcher.

```bash
# Chronological matching
OUTPUT_DIR="$PWD/outputs/chronological_seed0" \
  bash scripts/run_alfworld_scpo.sh vllm trainer.balance_batch=False

# Repeated credit after backtracking
OUTPUT_DIR="$PWD/outputs/repeated_seed0" SCPO_STRICT_PREFIX=0 \
  bash scripts/run_alfworld_scpo.sh vllm

# GiGPO
OUTPUT_DIR="$PWD/outputs/gigpo_seed0" SCPO_ENABLE=0 \
  bash scripts/run_alfworld_scpo.sh vllm
```

## Outputs and metrics

The default output directory is `outputs/<benchmark>_seed<seed>/`. It contains checkpoints, rollouts and the first five SCPO batch dumps. Set `SCPO_DUMP_MAX_STEPS=0` to disable dumps.

Metrics go to the console by default. After signing in to W&B, use this command to log to both destinations.

```bash
SEED=0 bash scripts/run_alfworld_scpo.sh vllm "trainer.logger=['console','wandb']"
```

The [SCPO hook](../scpo/integration.py) runs after the invalid-action penalty and before GiGPO estimates advantages. A rollout qualifies as a reference when the sum of its discounted step returns exceeds the success threshold.

| Metric | Meaning |
|:---|:---|
| `scpo/groups_with_reference` / `scpo/groups_total` | Fraction of groups with a successful rollout. |
| `scpo/strict_prefix` | 1 when each reference position earns credit at most once. |
| `scpo/used_action_obs` | 1 for action and observation pairs, 0 for observations alone. |
| `scpo/steps_filtered` | Number of invalid actions and empty or no-op observations filtered out. |
| `scpo/avg_match_ratio` | Mean fraction of the reference prefix matched. |
| `scpo/credited_steps_per_traj` | Mean credited steps per scored failed rollout. |
| `scpo/aux_reward_mean`, `scpo/aux_reward_max` | Mean and maximum bonuses across batch rows. |
