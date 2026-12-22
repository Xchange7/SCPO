# Training environment

[Project](../README.md) · [ALFWorld](#alfworld) · [WebShop](#webshop) · [Training and ablations](TRAINING.md)

For training, start from a Linux machine with four NVIDIA GPUs and a compatible CUDA toolkit. [Appendix A](https://arxiv.org/pdf/2606.25852#page=12) reports one node with four A800 80 GB GPUs, 32 CPU cores and approximately 2 TiB of RAM.

## 1. Check out the trainer

The SCPO patch targets [verl-agent commit `796ed310287fa605c9292a0fce07a86d79fde05e`](https://github.com/langfengQ/verl-agent/commit/796ed310287fa605c9292a0fce07a86d79fde05e). This revision declares [`verl 0.3.1.dev`](https://github.com/langfengQ/verl-agent/blob/796ed310287fa605c9292a0fce07a86d79fde05e/verl/version/version).

Start in the SCPO root and keep the same shell open. If you already have this revision, set `VERL_AGENT_DIR` to its absolute path and skip the clone and checkout commands.

```bash
export SCPO_DIR="$PWD"
export VERL_AGENT_DIR="$(dirname "$SCPO_DIR")/verl-agent"
git clone https://github.com/langfengQ/verl-agent.git "$VERL_AGENT_DIR"
git -C "$VERL_AGENT_DIR" checkout 796ed310287fa605c9292a0fce07a86d79fde05e
git -C "$VERL_AGENT_DIR" apply --check "$SCPO_DIR/patches/verl_agent_scpo_hook.patch"
git -C "$VERL_AGENT_DIR" apply "$SCPO_DIR/patches/verl_agent_scpo_hook.patch"
```

Apply the [patch](../patches/verl_agent_scpo_hook.patch) once. The Ray `TaskRunner` installs the [hook](../scpo/integration.py) in its own process when `SCPO_ENABLE=1`. The launchers add SCPO to `PYTHONPATH`. Checkouts with the original `integration_patch` import can use the [compatibility module](../integration_patch.py).

## 2. Prepare one benchmark

Choose the benchmark you want to train. Use separate environments if you run both.

| Benchmark | Python | PyTorch | vLLM | FlashAttention |
|:---|:---|:---|:---|:---|
| [ALFWorld](#alfworld) | 3.12 | 2.8.0 | 0.11.0 | 2.8.3 |
| [WebShop](#webshop) | 3.10 | 2.6.0 | 0.8.2 | 2.7.4.post1 |

### ALFWorld

The [training requirements](../requirements/alfworld.txt) include the main versions recorded in the original SCPO environment. Install FlashAttention after PyTorch so its build can use the installed CUDA runtime.

```bash
conda create -n scpo-alfworld python=3.12 -y
conda activate scpo-alfworld
python -m pip install -r "$SCPO_DIR/requirements/alfworld.txt" -e "$VERL_AGENT_DIR"
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip install -e "$SCPO_DIR"
export ALFWORLD_DATA="$HOME/.cache/alfworld"
alfworld-download -f
```

Check that `$ALFWORLD_DATA/json_2.1.1/valid_seen` exists. The trainer maps `eval_in_distribution` to this split. Run `alfworld-play-tw` to try a game. For compiler or wheel issues, check that PyTorch, FlashAttention and the CUDA toolkit target compatible versions.

### WebShop

Follow the [pinned upstream WebShop instructions](https://github.com/langfengQ/verl-agent/blob/796ed310287fa605c9292a0fce07a86d79fde05e/README.md#2-webshop) in a Python 3.10 environment. Its setup script installs dependencies, downloads the catalog and spaCy models, and builds the Lucene search indexes.

```bash
conda create -n scpo-webshop python=3.10 -y
conda activate scpo-webshop
cd "$VERL_AGENT_DIR/agent_system/environments/env_package/webshop/webshop"
bash setup.sh -d all
cd "$SCPO_DIR"
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip install -e "$VERL_AGENT_DIR"
python -m pip install vllm==0.8.2
python -m pip install -e "$SCPO_DIR"
```

Confirm that `java -version` finds the Java installation and the search indexes exist. The launcher sets `JAVA_HOME` to `CONDA_PREFIX` when unset. The upstream config selects the 1,000-item catalog by default. Append `env.webshop.use_small=False` to select the full catalog after preparing it.

## 3. Check model and data access

The launchers default to [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [BGE-Reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3). To use local snapshots, set the following paths in the active environment.

```bash
export QWEN_PATH=/models/Qwen2.5-1.5B-Instruct
export SCPO_POLICY_TOKENIZER_PATH="$QWEN_PATH"
export SCPO_RERANKER_PATH=/models/bge-reranker-v2-m3
```

The upstream preprocessing step loads `hiyouga/geometry3k` to construct placeholder rows for text rollouts. Cache it before going offline. The environments supply the actual tasks. Each launch writes the placeholder files under `~/data/verl-agent/text/`.

The default subprocess scorer shares GPU 0 with training. Set `SCPO_CUDA_DEVICE` to an allocated physical device with enough free memory. Ray does not reserve GPU memory for the child.

```bash
cd "$SCPO_DIR"
python -c 'import scpo, torch, transformers, verl, vllm
print(torch.__version__, torch.cuda.device_count())'
git -C "$VERL_AGENT_DIR" apply --reverse --check "$SCPO_DIR/patches/verl_agent_scpo_hook.patch"
```

The Python command prints your PyTorch version and the number of visible GPUs. The last command checks that the patch is present without changing the trainer. Continue to the [launch commands](../README.md#training).
