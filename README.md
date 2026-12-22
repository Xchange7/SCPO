<h1 align="center">SCPO</h1>

<p align="center">
  <strong>Semantic Consistency Policy Optimization for Reinforcement Learning of LLM Agents</strong>
</p>

<p align="center">
  Peng Xu<sup>1</sup> &nbsp; Sijia Chen<sup>1</sup> &nbsp; Junzhuo Li<sup>1,2</sup> &nbsp; Xuming Hu<sup>1,2</sup><br>
  <sup>1</sup> The Hong Kong University of Science and Technology (Guangzhou)<br>
  <sup>2</sup> The Hong Kong University of Science and Technology
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.25852"><img alt="arXiv 2606.25852" src="https://img.shields.io/badge/arXiv-2606.25852-B31B1B?style=flat-square"></a>
  <a href="https://arxiv.org/pdf/2606.25852"><img alt="Read the paper" src="https://img.shields.io/badge/Paper-PDF-27566F?style=flat-square"></a>
  <a href="https://wandb.ai/xchange-hkust/SCPO"><img alt="SCPO runs on Weights &amp; Biases" src="https://img.shields.io/badge/W%26B-Runs-FFBE00?style=flat-square&amp;logo=weightsandbiases&amp;logoColor=FFBE00"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-52677C?style=flat-square"></a>
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#learning-curves">Learning curves</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

**SCPO gives credit for useful steps in failed rollouts.** It uses the longest successful rollout for the same task as a reference. A frozen cross-encoder scores pairs of steps. When a match extends the longest reference prefix seen so far, SCPO adds a bonus to that step’s return before GiGPO estimates advantages.

[![A successful rollout puts an apple in the fridge. In a failed rollout, spotting the apple earns 0.45, spotting it again earns zero, and picking it up earns 0.35.](docs/assets/overview/scpo-compact.png)](docs/assets/overview/scpo-overview.pdf)

The agent earns credit for finding the apple and picking it up, even though it never puts the apple in the fridge. Seeing the apple twice earns credit only once.

## Results

| Algorithm | Task | Model | Success Rate (Paper) | Training Log |
| --- | --- | --- | --- | --- |
| SCPO | ALFWorld | Qwen2.5-1.5B-Instruct | 93.7% | [![View ALFWorld 1.5B on W&B](https://img.shields.io/badge/W%26B-view-FFBE00)](https://wandb.ai/xchange-hkust/SCPO/reports/SCPO-on-ALFWorld--VmlldzoxODQ2ODMxNQ==) |
| SCPO | ALFWorld | Qwen2.5-7B-Instruct | 95.3% | [![View ALFWorld 7B on W&B](https://img.shields.io/badge/W%26B-view-FFBE00)](https://wandb.ai/xchange-hkust/SCPO/reports/SCPO-on-ALFWorld--VmlldzoxODQ2ODMxNQ==) |
| SCPO | WebShop | Qwen2.5-1.5B-Instruct | 74.8% | [![View WebShop 1.5B on W&B](https://img.shields.io/badge/W%26B-view-FFBE00)](https://wandb.ai/xchange-hkust/SCPO/reports/SCPO-on-WebShop--VmlldzoxODQ2ODMxNg==) |
| SCPO | WebShop | Qwen2.5-7B-Instruct | 77.5% | [![View WebShop 7B on W&B](https://img.shields.io/badge/W%26B-view-FFBE00)](https://wandb.ai/xchange-hkust/SCPO/reports/SCPO-on-WebShop--VmlldzoxODQ2ODMxNg==) |

## Learning curves

[![Figure 3. Training in orange and validation in blue for Qwen2.5-Instruct 1.5B and 7B. Columns show ALFWorld success, WebShop success, and WebShop score.](docs/assets/learning-dynamics.png)](docs/assets/learning-dynamics.pdf)

**Figure 3.** Training (orange) and validation (blue) on ALFWorld and WebShop for Qwen2.5-Instruct at 1.5B and 7B.

## Training

SCPO uses [verl-agent at commit `796ed31`](https://github.com/langfengQ/verl-agent/commit/796ed310287fa605c9292a0fce07a86d79fde05e) (`verl 0.3.1.dev`). Both launchers default to Qwen2.5-1.5B-Instruct on four GPUs.

```bash
git clone https://github.com/Xchange7/SCPO.git
cd SCPO
```

Follow the [setup guide](docs/ENVIRONMENT.md), then run the command for your benchmark.

```bash
# ALFWorld
SEED=0 bash scripts/run_alfworld_scpo.sh vllm

# WebShop
SEED=0 bash scripts/run_webshop_scpo.sh vllm
```

Both launchers use reordered matching (`trainer.balance_batch=True`). See the [training guide](docs/TRAINING.md) for hyperparameters and ablations.

## Citation

```bibtex
@misc{xu2026semanticconsistencypolicyoptimization,
  title         = {Semantic Consistency Policy Optimization for Reinforcement Learning of {LLM} Agents},
  author        = {Peng Xu and Sijia Chen and Junzhuo Li and Xuming Hu},
  year          = {2026},
  eprint        = {2606.25852},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.25852}
}
```

## Acknowledgments

SCPO builds on [verl-agent and GiGPO](https://github.com/langfengQ/verl-agent) and [verl](https://github.com/verl-project/verl). We thank the teams behind [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop), [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [BGE](https://huggingface.co/BAAI/bge-reranker-v2-m3).

The SCPO code is released under the [MIT License](LICENSE).
