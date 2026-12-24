# HiSearch

**Training Adaptive Hybrid Search Agent via Rubric-Guided RL**

Anonymous submission for double-blind review.

[Installation](#installation) · [Data preparation](#data-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Additional experiments](experiments/README.md)

Use these instructions to train and evaluate a hybrid search policy. Dense retrieval returns the top three passages. Shell retrieval searches either Wiki18 or the candidates from a previous Dense call. The two tools share a budget of five calls per question.

## Installation

The policy uses Python 3.12, PyTorch 2.10 and vLLM 0.17 on Linux. The launchers target one node with eight GPUs and tensor parallelism of two. Run the commands from the repository root. Dense retrieval has a separate environment and can run on a separate machine.

<details>
<summary>Install the policy environment</summary>

The compiled kernels and the Qwen3.5 Transformers build require an ordered installation. [requirements.txt](requirements.txt) lists the reference versions.

```bash
conda create -n hisearch python=3.12 -y
conda activate hisearch
conda install -c conda-forge cuda-toolkit=12.8 \
  gxx_linux-64=12 gcc_linux-64=12 ripgrep -y
export CUDA_HOME="$CONDA_PREFIX"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"

python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install psutil packaging ninja wheel setuptools uv
MAX_JOBS=4 python -m pip install flash-attn==2.8.3 causal-conv1d==1.6.1 --no-build-isolation
python -m pip install flash-linear-attention==0.4.2

# Let vLLM establish its dependency tree before the pinned transformers build.
python -m pip install vllm==0.17.0
python -m pip install tensordict==0.12.2 ray==2.54.0 accelerate deepspeed peft \
  datasets hydra-core omegaconf codetiming dill einops pyarrow pandas wandb \
  sentencepiece tensorboard pylatexenc latex2sympy2_extended math_verify \
  torchdata flashinfer-python httpx
python -m pip install --no-deps \
  huggingface_hub==1.8.0 tokenizers==0.22.2 safetensors==0.7.0
python -m pip install --no-deps \
  'transformers @ git+https://github.com/huggingface/transformers.git@f048e845684894fe60440bb8506f26ffaf7b69ac'

export PYTHONPATH="$PWD:$PWD/third_party/verl:${PYTHONPATH:-}"
```

</details>

## Data preparation

The QA splits are included in `data/`. Use the files in place. Run `sha256sum -c data/SHA256SUMS` from the repository root to check their integrity.

| File | Questions | Sources |
|---|---:|---|
| `data/train.jsonl` | 169,615 | Natural Questions and HotpotQA |
| `data/validation.jsonl` | 1,000 | 500 questions from each training domain |
| `data/test.jsonl` | 3,125 | 500 each from Natural Questions, HotpotQA, TriviaQA, PopQA, 2WikiMultiHopQA and MuSiQue, plus 125 from Bamboogle |

Each JSON line contains `id`, `source`, `source_id`, `question` and `golden_answers`. Only the question enters the policy prompt. The QA data comes from the FlashRAG benchmark collection and remains subject to the terms of the original datasets.

### Wiki18 retrieval

The training and test environments use the same 21,015,324 Wiki18 passages. The index setup uses [uv](https://github.com/astral-sh/uv) to install the dense retriever dependencies and prepares the frozen E5-base-v2 encoder, FAISS index and passage offsets.

```bash
bash scripts/prepare_corpus.sh
git clone https://github.com/PeterGriffinJin/Search-R1.git ../Search-R1
bash scripts/build_index.sh
bash scripts/start_retriever.sh
```

Leave the service running. The default endpoint is `http://127.0.0.1:8000/retrieve`. For a separate retriever host, set `HISEARCH_DENSE_URL` in the policy environment and keep an identical corpus and offset manifest on the policy host.

**Shell execution** processes model-generated commands. Use a dedicated, isolated environment with no unrelated files or credentials. See the [restricted search setup](experiments/README.md#efficiency) for resource isolation and CUDA acceleration.

## Training

In a second terminal, activate the policy environment. Place a local copy of the pretrained Qwen3.5 backbone in `models/Qwen3.5-4B/` or `models/Qwen3.5-9B/`. To use another location, set `HISEARCH_MODEL_PATH` to the corresponding local directory.

Configure a DeepSeek V4.1 Flash grader with an OpenAI-compatible endpoint that supports structured JSON responses. Copy `.env.example` to `.env`, then fill in the URL, model ID and API key locally. The grader receives the question and the visible trajectory during training. It has no access to the answer aliases.

```bash
conda activate hisearch
set -a
source .env
set +a
```

Choose one command for the desired backbone. Append `--check-config` to inspect a configuration before starting the job.

```bash
bash scripts/train_4b.sh
```

```bash
bash scripts/train_9b.sh
```

The 4B and 9B [training configurations](configs/grpo.yaml) start GRPO directly from pretrained weights. Use 120 updates, 128 questions per update and five trajectories per question. The learning rate reaches 1e-6 after ten warmup updates. The KL loss coefficient is 0.001.

Each applicable pass under the [five fixed criteria](hisearch/rubric/criteria.json) adds 0.1 to answer F1. An uncertain or inapplicable grade masks that criterion across the question group. Invalid answers receive −1. Exclude trajectories with missing grades after retries and retain groups with at least two trajectories.

### Checkpoint selection and export

Evaluate at updates 40, 80 and 120. Select the highest mean validation F1 across Natural Questions and HotpotQA, breaking ties in favor of the earlier update. Set `RUN` to the training output directory printed by the launcher. Export the selected checkpoint to a new directory for the corresponding model size.

```bash
mkdir -p models
bash scripts/export.sh "$RUN/best_checkpoint" models/policy-4B
```

For the larger model, use `models/policy-9B` as the export destination.

## Evaluation

Use the same Wiki18 corpus and retrieval service. Choose the command matching your exported policy. The commands below use the default local export directories. To evaluate a different local export, set `HISEARCH_MODEL_PATH` to that directory instead.

```bash
unset HISEARCH_MODEL_PATH HISEARCH_RUBRIC_API_KEY
bash scripts/evaluate.sh --model 4b
```

```bash
unset HISEARCH_MODEL_PATH HISEARCH_RUBRIC_API_KEY
bash scripts/evaluate.sh --model 9b
```

Generate one greedy response per question without a grader. The scorer verifies the test IDs and answer aliases, computes the best token F1 over aliases and averages the seven benchmark means with equal weights. Calls per question includes both tools and averages over the full test split.

To score a local evaluation separately, set `EVAL_DIR` to its output directory and run the following command.

```bash
python -m hisearch.evaluation.data --score "$EVAL_DIR/val_rollouts/0.jsonl"
```

See [additional reproduction commands](experiments/README.md) for retrieval baselines, ablations, routing rules, efficiency measurements and CPU tests.

## License

The code is distributed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attribution.
